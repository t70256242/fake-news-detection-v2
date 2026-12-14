"""Aggregate saved runs (reports/runs/*.json) into results.md, CSV tables and figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ORDER = ["v1", "dedup", "clean"]
ADJ_ORDER = ["passthrough", "majority", "soft_vote", "weighted", "stacking", "gated"]
COLORS = {"v1": "#9aa5b1", "dedup": "#5b8def", "clean": "#1f3b73"}


def _load(out: Path) -> list[dict]:
    runs = [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "runs").glob("*.json"))
    ]
    if not runs:
        raise SystemExit(f"No runs found in {out / 'runs'}. Run `python -m fnd2 run` first.")
    return runs


def _ms(series: pd.Series, pct: bool = True, digits: int = 2) -> str:
    """mean ± std, as percentages by default."""
    k = 100 if pct else 1
    m, s = series.mean() * k, series.std(ddof=0) * k
    return f"{m:.{digits}f} ± {s:.{digits}f}" if len(series) > 1 else f"{m:.{digits}f}"


def _frames(runs):
    adj, agents, abl, head, ref = [], [], [], [], []
    for r in runs:
        base = {"protocol": r["protocol"], "seed": r["seed"]}
        head.append(
            {
                **base,
                **{f"data_{k}": v for k, v in r["data"].items() if k != "protocol"},
                "shortcut_accuracy": r["shortcut_rule"]["accuracy"],
            }
        )
        adj += [{**base, **row} for row in r["adjudicators"]]
        agents += [{**base, **row} for row in r["agents"]]
        abl += [{**base, **row} for row in r["ablation"]]
        ref += [{**base, **row} for row in r.get("reference", [])]
    frames = (head, adj, agents, abl, ref)
    return tuple(pd.DataFrame(f) for f in frames)


def build_report(out: Path) -> None:
    runs = _load(out)
    head, adj, agents, abl, ref = _frames(runs)
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    protocols = [p for p in ORDER if p in set(head["protocol"])]

    # ------------------------------------------------------------ table 1: before / after
    rows = []
    for p in protocols:
        h, a = head[head.protocol == p], adj[adj.protocol == p]
        base = a[a.name == "passthrough"]
        voting = a[a.name != "passthrough"]
        best = voting.groupby("name")["accuracy"].mean().idxmax() if len(voting) else None
        b = voting[voting.name == best] if best else None
        rows.append(
            {
                "Protocol": p,
                "Seeds": len(h),
                "Test articles": int(h["data_test"].mean()),
                "Test items also in train": int(h["data_train_test_text_overlap"].mean()),
                "One-word rule acc (%)": _ms(h["shortcut_accuracy"]),
                "ML baseline acc (%)": _ms(base["accuracy"]),
                "ML baseline errors": _ms(base["errors"], pct=False, digits=1),
                "Best adjudicator (4 agents)": best or "-",
                "Its accuracy (%)": _ms(b["accuracy"]) if best else "-",
                "Errors fixed / broken": (
                    f"{b['fixed'].mean():.0f} / {b['broken'].mean():.0f}" if best else "-"
                ),
            }
        )
    t1 = pd.DataFrame(rows)

    # ------------------------------------------------------------ table 2: adjudicators
    def adj_table(p):
        rows = []
        for name in ADJ_ORDER:
            a = adj[(adj.protocol == p) & (adj.name == name)]
            if a.empty:
                continue
            rows.append(
                {
                    "Adjudicator": name,
                    "Accuracy (%)": _ms(a["accuracy"]),
                    "Macro-F1 (%)": _ms(a["macro_f1"]),
                    "Errors": _ms(a["errors"], pct=False, digits=1),
                    "Fixed": f"{a['fixed'].mean():.1f}",
                    "Broken": f"{a['broken'].mean():.1f}",
                    "Seeds with p<0.05": f"{int((a['p_value'] < 0.05).sum())}/{len(a)}",
                    "ROC-AUC": _ms(a["roc_auc"], pct=False, digits=4),
                    "ECE": _ms(a["ece"], pct=False, digits=4),
                }
            )
        return pd.DataFrame(rows)

    # ------------------------------------------------------------ table 3: agents alone
    def agent_table(p):
        g = agents[agents.protocol == p].groupby("name", sort=False)
        return pd.DataFrame(
            {
                "Agent": list(g.groups),
                "Accuracy (%)": [_ms(x["accuracy"]) for _, x in g],
                "ROC-AUC": [_ms(x["roc_auc"], pct=False, digits=4) for _, x in g],
                "Fit (s)": [f"{x['fit_seconds'].mean():.1f}" for _, x in g],
                "Predict (ms / 1k docs)": [
                    f"{x['predict_ms_per_1k_docs'].mean():.0f}" for _, x in g
                ],
            }
        )

    # ------------------------------------------------------------ table 4: ablation
    def ablation_table(p, adj_name="stacking"):
        a = abl[(abl.protocol == p) & (abl.adjudicator == adj_name)]
        if a.empty:
            return pd.DataFrame()
        full = a[a.kind == "full"].groupby("seed")["accuracy"].first()
        rows = []
        for kind in ("full", "leave_one_out", "single"):
            for agents_key, x in a[a.kind == kind].groupby("agents", sort=False):
                delta = (x.set_index("seed")["accuracy"] - full).dropna()
                rows.append(
                    {
                        "Configuration": {
                            "full": "all agents",
                            "leave_one_out": f"without {x['dropped'].iloc[0]}",
                            "single": f"only {agents_key}",
                        }[kind],
                        "Accuracy (%)": _ms(x["accuracy"]),
                        "Δ vs all agents (pp)": "-" if kind == "full" else _ms(delta),
                        "Errors": _ms(x["errors"], pct=False, digits=1),
                        "vs ML baseline: fixed / broken": (
                            f"{x['fixed'].mean():.0f} / {x['broken'].mean():.0f}"
                        ),
                    }
                )
        return pd.DataFrame(rows)

    # ------------------------------------------------------------ table 5: stronger single model
    def reference_table(p):
        r = ref[ref.protocol == p] if not ref.empty else ref
        if r.empty:
            return pd.DataFrame()
        rows = []
        for name, x in r.groupby("name", sort=False):
            single = name.startswith("linear_text")
            rows.append(
                {
                    "System": name,
                    "Accuracy (%)": _ms(x["accuracy"]),
                    "Errors": _ms(x["errors"], pct=False, digits=1),
                    "Compared with": "ML baseline (RF)" if single else "linear_text",
                    "Fixed / broken": f"{x['fixed'].mean():.0f} / {x['broken'].mean():.0f}",
                    "Seeds with p<0.05": f"{int((x['p_value'] < 0.05).sum())}/{len(x)}",
                }
            )
        return pd.DataFrame(rows)

    # ------------------------------------------------------------ figures
    _fig_before_after(head, adj, ref, protocols, figs / "before_after.png")
    for p in ("dedup", "clean"):
        if p in protocols:
            _fig_fixed_broken(adj, p, figs / f"fixed_vs_broken_{p}.png")
            _fig_ablation(abl, p, figs / f"ablation_{p}.png")

    # ------------------------------------------------------------ write
    t1.to_csv(out / "table_before_after.csv", index=False)
    md = [
        "# Results",
        "",
        "Mean ± standard deviation over seeds. `v1` uses the dissertation's single fixed split.",
        "",
        "## Before / after",
        "",
        t1.to_markdown(index=False),
        "",
        "![Before and after](figures/before_after.png)",
        "",
    ]
    for p in [p for p in ("clean", "dedup", "v1") if p in protocols]:
        at = adj_table(p)
        at.to_csv(out / f"table_adjudicators_{p}.csv", index=False)
        ag = agent_table(p)
        ag.to_csv(out / f"table_agents_{p}.csv", index=False)
        md += [
            f"## Protocol `{p}`",
            "",
            "### Adjudicators (combining all four agents)",
            "",
            at.to_markdown(index=False),
            "",
            "### Each agent on its own",
            "",
            ag.to_markdown(index=False),
            "",
        ]
        rt = reference_table(p)
        if not rt.empty:
            rt.to_csv(out / f"table_reference_{p}.csv", index=False)
            md += [
                "### Against a stronger single model (TF-IDF + logistic regression)",
                "",
                rt.to_markdown(index=False),
                "",
            ]
        ab = ablation_table(p)
        if not ab.empty:
            ab.to_csv(out / f"table_ablation_{p}.csv", index=False)
            md += [
                "### Ablation (stacking adjudicator)",
                "",
                ab.to_markdown(index=False),
                "",
                f"![Fixed vs broken](figures/fixed_vs_broken_{p}.png)",
                f"![Ablation](figures/ablation_{p}.png)",
                "",
            ]
    clean_runs = [r for r in runs if r["protocol"] == "clean"]
    if clean_runs:
        md += [
            "## What the feature agents learned (clean protocol, first seed)",
            "",
            "Standardised logistic-regression weights; positive = pushes towards *fake*.",
            "",
        ]
        for name, rows_ in clean_runs[0]["agent_explanations"].items():
            top = pd.DataFrame(rows_).head(5)
            md += [
                f"**{name}**: "
                + ", ".join(
                    f"`{r.feature}` ({r.weight_towards_fake:+.2f})" for r in top.itertuples()
                ),
                "",
            ]
    (out / "results.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def _fig_before_after(head, adj, ref, protocols, path):
    labels = [
        "One-word rule\n('Reuters')",
        "ML baseline\n(TF-IDF + RF)",
        "Best adjudicator\n(4 agents)",
        "4 agents +\nlinear text model",
    ]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    width = 0.8 / len(protocols)
    for i, p in enumerate(protocols):
        a = adj[adj.protocol == p]
        voting = a[a.name != "passthrough"].groupby("name")["accuracy"].mean()
        r = (
            ref[(ref.protocol == p) & (ref.name == "stacking (4 agents + linear_text)")]
            if len(ref)
            else ref
        )
        vals = [
            head[head.protocol == p]["shortcut_accuracy"].mean(),
            a[a.name == "passthrough"]["accuracy"].mean(),
            voting.max() if len(voting) else float("nan"),
            r["accuracy"].mean() if len(r) else float("nan"),
        ]
        xs = [j + (i - (len(protocols) - 1) / 2) * width for j in range(len(labels))]
        heights = [v * 100 for v in vals]
        bars = ax.bar(xs, heights, width, label=p, color=COLORS.get(p))
        ax.bar_label(
            bars, labels=["" if h != h else f"{h:.1f}" for h in heights], fontsize=8, padding=2
        )
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylim(40, 103)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Accuracy under each evaluation protocol")
    ax.legend(
        title="Protocol", ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(
        0.01, 0.01, "v1 has no validation split, so no tuned adjudicators", fontsize=7, color="#666"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _fig_fixed_broken(adj, p, path):
    a = adj[(adj.protocol == p) & (adj.name != "passthrough")]
    g = (
        a.groupby("name")[["fixed", "broken"]]
        .mean()
        .reindex([n for n in ADJ_ORDER if n in set(a.name)])
    )
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(g.index, g["fixed"], color="#2e8b57", label="errors fixed (ML wrong → right)")
    ax.barh(g.index, -g["broken"], color="#c0392b", label="errors introduced (ML right → wrong)")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Test articles (mean over seeds)")
    ax.set_title(f"What each adjudicator changes vs the ML baseline ({p})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _fig_ablation(abl, p, path):
    a = abl[(abl.protocol == p) & (abl.adjudicator == "stacking")]
    full = a[a.kind == "full"].groupby("seed")["accuracy"].first()
    loo = a[a.kind == "leave_one_out"]
    deltas = {
        d: ((x.set_index("seed")["accuracy"] - full) * 100).mean()
        for d, x in loo.groupby("dropped")
    }
    s = pd.Series(deltas).sort_values()
    fig, ax = plt.subplots(figsize=(6, 3))
    bars = ax.barh(
        [f"without {k}" for k in s.index],
        s.values,
        color=["#c0392b" if v < 0 else "#2e8b57" for v in s.values],
    )
    ax.bar_label(bars, fmt="%+.2f", fontsize=8, padding=3)
    ax.set_xlim(min(s.min() * 1.25, -0.1), 0.3)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Change in accuracy vs all agents (percentage points)")
    ax.set_title(f"Ablation: remove one agent (stacking, {p})")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
