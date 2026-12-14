"""Leakage audit: why the v1 numbers were optimistic, measured on the raw data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from fnd2.cleaning import CUE_RULES, deduplicate, strip_source_cues
from fnd2.data import FAKE, PROTOCOLS, make_split
from fnd2.experiment import shortcut_rule


def _top_features(train: pd.DataFrame, test: pd.DataFrame, k: int = 15) -> dict:
    vec = TfidfVectorizer(max_features=10_000, ngram_range=(1, 2), min_df=2)
    X = vec.fit_transform(train["text"])
    lr = LogisticRegression(C=4, max_iter=2000).fit(X, train["label"])
    acc = accuracy_score(test["label"], lr.predict(vec.transform(test["text"])))
    names = np.array(vec.get_feature_names_out())
    order = np.argsort(lr.coef_[0])
    return {
        "linear_model_accuracy": round(float(acc), 4),
        "top_real": names[order[:k]].tolist(),
        "top_fake": names[order[-k:]][::-1].tolist(),
    }


def run_audit(df: pd.DataFrame, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    fake, real = df[df["label"] == FAKE]["text"], df[df["label"] != FAKE]["text"]
    _, dedup_report = deduplicate(df)

    cues = []
    for rule in CUE_RULES:
        cues.append(
            {
                "rule": rule.name,
                "fake_pct": round(100 * fake.str.contains(rule.pattern).mean(), 1),
                "real_pct": round(100 * real.str.contains(rule.pattern).mean(), 1),
                "why": rule.why,
            }
        )

    v1 = make_split(df, PROTOCOLS["v1"], 42)
    clean = make_split(df, PROTOCOLS["clean"], 0)
    audit = {
        "rows": len(df),
        "fake": int((df["label"] == FAKE).sum()),
        "real": int((df["label"] != FAKE).sum()),
        "dedup": dedup_report,
        "empty_text_fake_share": round(
            float((df[df["text"].str.strip() == ""]["label"] == FAKE).mean()), 4
        ),
        "v1_test_items_also_in_train": v1.prep_report["train_test_text_overlap"],
        "one_word_rule_accuracy": {
            "v1": round(accuracy_score(v1.test["label"], shortcut_rule(v1.test["text"]) >= 0.5), 4),
            "clean": round(
                accuracy_score(clean.test["label"], shortcut_rule(clean.test["text"]) >= 0.5), 4
            ),
        },
        "cue_prevalence": cues,
        "shortcut_features_v1": _top_features(v1.train, v1.test),
        "shortcut_features_clean": _top_features(clean.train, clean.test),
        "example_cleaning": {
            "before": real.iloc[0][:160],
            "after": strip_source_cues(real.iloc[0])[:160],
        },
    }
    (out / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (out / "audit.md").write_text(audit_markdown(audit), encoding="utf-8")
    print(audit_markdown(audit))
    return audit


def audit_markdown(a: dict) -> str:
    d = a["dedup"]
    lines = [
        "# Leakage audit (ISOT)",
        "",
        f"- {a['rows']:,} articles ({a['fake']:,} fake / {a['real']:,} real)",
        f"- {d['dropped_empty']} empty texts, "
        f"{a['empty_text_fake_share']:.1%} of them labelled fake",
        f"- {d['dropped_duplicates']:,} duplicate texts (after removing empties)",
        f"- **v1 split: {a['v1_test_items_also_in_train']:,} of the test articles also appear in "
        f"the training set**",
        f"- **One-word rule** ('mentions Reuters' -> real): "
        f"{a['one_word_rule_accuracy']['v1']:.2%} accuracy on the v1 test set, "
        f"{a['one_word_rule_accuracy']['clean']:.2%} after cleaning",
        "",
        "## Source cues (share of articles containing each cue)",
        "",
        "| Rule | Fake | Real | Why it is removed |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| `{c['rule']}` | {c['fake_pct']}% | {c['real_pct']}% | {c['why']} |"
        for c in a["cue_prevalence"]
    ]
    for key, title in (
        ("shortcut_features_v1", "v1 protocol"),
        ("shortcut_features_clean", "clean protocol"),
    ):
        s = a[key]
        lines += [
            "",
            f"## Most label-predictive n-grams, {title} (TF-IDF + logistic regression, "
            f"accuracy {s['linear_model_accuracy']:.2%})",
            "",
            f"- **real:** {', '.join(s['top_real'])}",
            f"- **fake:** {', '.join(s['top_fake'])}",
        ]
    ex = a["example_cleaning"]
    lines += [
        "",
        "## Cleaning example",
        "",
        f"- before: `{ex['before']}`",
        f"- after: `{ex['after']}`",
    ]
    return "\n".join(lines) + "\n"
