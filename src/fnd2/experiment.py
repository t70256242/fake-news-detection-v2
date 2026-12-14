"""One experiment = one protocol x one seed: train agents, combine them, evaluate, ablate."""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fnd2.adjudicators import ADJUDICATORS, Adjudicator, Stacking
from fnd2.agents import AGENT_CLASSES, FeatureAgent, LinearTextModel
from fnd2.data import Protocol, make_split
from fnd2.metrics import bootstrap_diff_ci, mcnemar, score

BASELINE = "ml"


def shortcut_rule(texts: pd.Series) -> np.ndarray:
    """The one-word 'classifier': mentions Reuters -> real, else fake. P(fake) in {0, 1}."""
    return (~texts.str.contains("reuters", case=False, regex=False)).astype(float).to_numpy()


def _compare(y, base_p, p, seed) -> dict:
    base_pred, pred = (base_p >= 0.5).astype(int), (p >= 0.5).astype(int)
    lo, hi = bootstrap_diff_ci(y, base_pred, pred, seed=seed)
    return mcnemar(y, base_pred, pred) | {"acc_diff_ci95": [lo, hi]}


def _evaluate(name, adj: Adjudicator, val_probs, test_probs, y_val, y_test, base_p, seed) -> dict:
    if adj.needs_validation:
        if val_probs is None:
            return {}
        adj.fit(val_probs, y_val)
    p = adj.predict_proba(test_probs)
    return {
        "name": name,
        **score(y_test, p),
        **_compare(y_test, base_p, p, seed),
        **adj.describe(),
    }, p


def run_experiment(
    df: pd.DataFrame,
    protocol: Protocol,
    seed: int,
    out_dir: Path,
    n_estimators: int = 100,
    log=print,
) -> dict:
    t_start = time.perf_counter()
    split = make_split(df, protocol, seed)
    y_test = split.test["label"].to_numpy()
    y_val = None if split.val is None else split.val["label"].to_numpy()
    log(f"[{protocol.name} seed={split.seed}] {split.prep_report}")

    # ---------------------------------------------------------------- agents
    val_probs, test_probs, agent_rows, explanations = {}, {}, [], {}
    for name, cls in AGENT_CLASSES.items():
        kwargs = {"n_estimators": n_estimators} if name == "ml" else {}
        agent = cls(seed=split.seed, **kwargs).fit(split.train["text"], split.train["label"])
        test_probs[name] = agent.predict_proba(split.test["text"])
        if split.val is not None:
            val_probs[name] = agent.predict_proba(split.val["text"])
        agent_rows.append(
            {
                "name": name,
                **score(y_test, test_probs[name]),
                "fit_seconds": round(agent.fit_seconds, 2),
                "predict_ms_per_1k_docs": round(agent.predict_seconds_per_1k * 1000, 1),
            }
        )
        if isinstance(agent, FeatureAgent):
            explanations[name] = agent.explain().to_dict(orient="records")
        log(f"  agent {name:12s} acc={agent_rows[-1]['accuracy']:.4f} fit={agent.fit_seconds:.1f}s")
    val_probs = val_probs or None
    base_p = test_probs[BASELINE]

    # ---------------------------------------------------------------- adjudicators (all agents)
    adjudicator_rows, adj_test_probs = [], {}
    for name, cls in ADJUDICATORS.items():
        result = _evaluate(name, cls(), val_probs, test_probs, y_val, y_test, base_p, split.seed)
        if result:
            row, p = result
            adjudicator_rows.append(row)
            adj_test_probs[name] = p
            log(
                f"  adjudicator {name:12s} acc={row['accuracy']:.4f} fixed={row['fixed']} "
                f"broken={row['broken']} p={row['p_value']:.3g}"
            )

    # ---------------------------------------------------------------- stronger single model
    # Does the multi-agent system beat a *better* single model, not only the v1 Random Forest?
    reference_rows = []
    ref = LinearTextModel(seed=split.seed).fit(split.train["text"], split.train["label"])
    ref_test = ref.predict_proba(split.test["text"])
    reference_rows.append(
        {
            "name": "linear_text (single model)",
            **score(y_test, ref_test),
            **_compare(y_test, base_p, ref_test, split.seed),
        }
    )
    log(f"  reference linear_text  acc={reference_rows[-1]['accuracy']:.4f}")
    candidates = {"stacking (4 agents)": adj_test_probs.get("stacking")}
    if val_probs is not None:
        ext_val = {**val_probs, "linear_text": ref.predict_proba(split.val["text"])}
        ext_test = {**test_probs, "linear_text": ref_test}
        candidates["stacking (4 agents + linear_text)"] = (
            Stacking().fit(ext_val, y_val).predict_proba(ext_test)
        )
    for name, p in candidates.items():
        if p is None:
            continue
        row = {"name": name, **score(y_test, p), **_compare(y_test, ref_test, p, split.seed)}
        reference_rows.append(row)
        log(
            f"  vs linear_text: {name:34s} acc={row['accuracy']:.4f} "
            f"fixed={row['fixed']} broken={row['broken']} p={row['p_value']:.3g}"
        )

    # ---------------------------------------------------------------- ablation
    ablation_rows = []
    agents = list(test_probs)
    if val_probs is not None:
        subsets = [s for r in range(1, len(agents) + 1) for s in itertools.combinations(agents, r)]
        for adj_name in ("stacking", "soft_vote"):
            for subset in subsets:
                vp = {k: val_probs[k] for k in subset}
                tp = {k: test_probs[k] for k in subset}
                row, _ = _evaluate(
                    adj_name, ADJUDICATORS[adj_name](), vp, tp, y_val, y_test, base_p, split.seed
                )
                kind = (
                    "full"
                    if len(subset) == len(agents)
                    else "leave_one_out"
                    if len(subset) == len(agents) - 1
                    else "single"
                    if len(subset) == 1
                    else "other"
                )
                dropped = sorted(set(agents) - set(subset))
                ablation_rows.append(
                    {
                        "adjudicator": adj_name,
                        "agents": "+".join(subset),
                        "kind": kind,
                        "dropped": "+".join(dropped),
                        **{
                            k: row[k]
                            for k in (
                                "accuracy",
                                "macro_f1",
                                "errors",
                                "fixed",
                                "broken",
                                "p_value",
                            )
                        },
                    }
                )

    # ---------------------------------------------------------------- save
    result = {
        "protocol": protocol.name,
        "protocol_description": protocol.description,
        "seed": split.seed,
        "data": split.prep_report,
        "shortcut_rule": score(y_test, shortcut_rule(split.test["text"])),
        "agents": agent_rows,
        "adjudicators": adjudicator_rows,
        "reference": reference_rows,
        "ablation": ablation_rows,
        "agent_explanations": explanations,
        "runtime_seconds": round(time.perf_counter() - t_start, 1),
    }
    run_dir = out_dir / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{protocol.name}_seed{split.seed}"
    (run_dir / f"{stem}.json").write_text(
        json.dumps(result, indent=2, default=float), encoding="utf-8"
    )
    preds = pd.DataFrame(
        {
            "label": y_test,
            **{f"agent_{k}": v for k, v in test_probs.items()},
            **{f"adj_{k}": v for k, v in adj_test_probs.items()},
        },
        index=split.test.index,
    )
    preds.round(5).to_csv(run_dir / f"{stem}_test_predictions.csv.gz", index_label="row")
    log(f"  done in {result['runtime_seconds']}s")
    return result
