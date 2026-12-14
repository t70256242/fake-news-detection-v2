"""Fast tests on tiny synthetic data: no dataset download needed."""

import numpy as np
import pandas as pd
import pytest

from fnd2.adjudicators import ADJUDICATORS, Gated, Majority, Passthrough, Stacking, Weighted
from fnd2.agents import EvidenceAgent, LinguisticAgent, MLAgent, StatisticalAgent
from fnd2.cleaning import deduplicate, strip_source_cues
from fnd2.data import PROTOCOLS, make_split
from fnd2.experiment import run_experiment, shortcut_rule
from fnd2.metrics import bootstrap_diff_ci, expected_calibration_error, mcnemar, score

# ------------------------------------------------------------------ cleaning


@pytest.mark.parametrize(
    "raw,gone",
    [
        ("WASHINGTON (Reuters) - The Senate voted on Tuesday.", ["Reuters", "WASHINGTON"]),
        ("He told Reuters the plan was dead.", ["Reuters"]),
        ("Wow. Featured image via Getty Images. More text", ["Featured image", "Getty"]),
        ("Look pic.twitter.com/abc123 here", ["pic.twitter"]),
        ("See https://example.com/x and bit.ly/2abc now", ["https", "bit.ly"]),
        ("Thanks @realDonaldTrump for nothing", ["@real"]),
        ("They don't care", ["'"]),
    ],
)
def test_strip_source_cues_removes_cue(raw, gone):
    cleaned = strip_source_cues(raw)
    for token in gone:
        assert token not in cleaned


def test_apostrophe_normalisation_matches_both_styles():
    assert strip_source_cues("don't") == strip_source_cues("don t") == strip_source_cues("don’t")


def test_cleaning_keeps_ordinary_content():
    text = "The minister said the budget would rise by 5 percent next year."
    assert strip_source_cues(text) == text


def test_deduplicate_drops_empty_conflicting_and_duplicates():
    df = pd.DataFrame(
        {
            "text": ["a b", "A  B", "", "   ", "same", "same", "unique"],
            "label": [1, 1, 1, 0, 1, 0, 0],
        }
    )
    out, rep = deduplicate(df)
    assert rep["dropped_empty"] == 2
    assert rep["dropped_conflicting_label"] == 2  # "same" has both labels
    assert rep["dropped_duplicates"] == 1  # "A  B" duplicates "a b"
    assert sorted(out["text"]) == ["a b", "unique"]


# ------------------------------------------------------------------ data / splits


def _synthetic(n=400, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fake_words = ["shocking", "watch", "you", "won", "believe", "this", "hillary", "gop", "just"]
    real_words = [
        "said",
        "minister",
        "on",
        "tuesday",
        "statement",
        "officials",
        "according",
        "to",
        "percent",
    ]
    common = [
        "the",
        "of",
        "and",
        "a",
        "to",
        "in",
        "policy",
        "government",
        "vote",
        "country",
        "people",
    ]
    rows = []
    for i in range(n):
        label = i % 2
        vocab = fake_words if label else real_words
        words = rng.choice(vocab + common, size=rng.integers(30, 80)).tolist()
        text = " ".join(words).capitalize() + ("!" if label else ".")
        if not label:
            text = "LONDON (Reuters) - " + text
        rows.append({"text": text, "label": label, "title": "", "subject": "", "date": ""})
    df = pd.DataFrame(rows)
    return pd.concat([df, df.iloc[:20]], ignore_index=True)  # inject duplicates


def test_dedup_protocol_has_no_train_test_overlap():
    split = make_split(_synthetic(), PROTOCOLS["dedup"], seed=1)
    assert split.prep_report["train_test_text_overlap"] == 0
    assert split.val is not None and len(split.val) > 0


def test_v1_protocol_keeps_duplicates_and_fixed_seed():
    split = make_split(_synthetic(), PROTOCOLS["v1"], seed=7)
    assert split.seed == 42 and split.val is None
    assert split.prep_report["rows"] == 420


def test_clean_protocol_removes_shortcut():
    split = make_split(_synthetic(), PROTOCOLS["clean"], seed=0)
    assert not split.test["text"].str.contains("Reuters").any()


# ------------------------------------------------------------------ agents


@pytest.mark.parametrize("cls", [LinguisticAgent, StatisticalAgent, EvidenceAgent])
def test_feature_agents_have_named_features(cls):
    agent = cls()
    assert len(agent.features("Hello there! Is this real? They said so on Monday.")) == len(
        agent.feature_names
    )


def test_agents_learn_and_return_probabilities():
    df = _synthetic()
    for cls in (MLAgent, LinguisticAgent, EvidenceAgent):
        kwargs = {"n_estimators": 10, "max_features": 500} if cls is MLAgent else {}
        agent = cls(**kwargs).fit(df["text"], df["label"])
        p = agent.predict_proba(df["text"])
        assert p.shape == (len(df),) and ((p > 0) & (p < 1)).all()
        assert np.mean((p >= 0.5) == df["label"]) > 0.8


# ------------------------------------------------------------------ adjudicators


@pytest.fixture
def probs():
    y = np.array([1, 1, 0, 0, 1, 0])
    return y, {
        "ml": np.array([0.9, 0.55, 0.2, 0.45, 0.6, 0.1]),
        "linguistic": np.array([0.8, 0.9, 0.3, 0.1, 0.7, 0.4]),
        "evidence": np.array([0.7, 0.8, 0.4, 0.2, 0.2, 0.3]),
    }


def test_passthrough_is_exactly_ml(probs):
    _, p = probs
    assert np.array_equal(Passthrough().predict_proba(p), p["ml"])


def test_majority_can_overrule_ml(probs):
    _, p = probs
    out = Majority().predict_proba(p)
    assert out[3] < 0.5  # ML says 0.45 (real), others agree real -> stays real
    p2 = {**p, "ml": np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1])}
    assert Majority().predict_proba(p2)[0] >= 0.5  # two of three say fake -> fake


def test_majority_tie_goes_to_ml():
    p = {"ml": np.array([0.9]), "other": np.array([0.1])}
    assert Majority().predict_proba(p)[0] == pytest.approx(0.9)


def test_weighted_ignores_useless_agents(probs):
    y, p = probs
    p = {**p, "noise": np.where(y == 1, 0.2, 0.8)}  # always wrong
    w = Weighted().fit(p, y).weights
    assert w["noise"] == 0 and sum(w.values()) == pytest.approx(1)


def test_stacking_and_gated_fit_on_validation(probs):
    y, p = probs
    s = Stacking().fit(p, y)
    assert s.predict_proba(p).shape == y.shape and set(s.describe()["coefficients"]) == set(p)
    g = Gated().fit(p, y)
    assert 0 <= g.tau <= 0.9


def test_every_adjudicator_returns_valid_probabilities(probs):
    y, p = probs
    for cls in ADJUDICATORS.values():
        adj = cls()
        if adj.needs_validation:
            adj.fit(p, y)
        out = adj.predict_proba(p)
        assert out.shape == y.shape and ((out >= 0) & (out <= 1)).all()


# ------------------------------------------------------------------ metrics


def test_mcnemar_counts_and_identical_systems():
    y = np.array([1, 1, 0, 0])
    r = mcnemar(y, np.array([1, 0, 0, 1]), np.array([1, 1, 0, 0]))
    assert (r["fixed"], r["broken"], r["changed"]) == (2, 0, 2)
    assert mcnemar(y, y, y)["p_value"] == 1.0


def test_bootstrap_ci_contains_true_difference():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    a = np.where(rng.random(2000) < 0.9, y, 1 - y)
    b = np.where(rng.random(2000) < 0.95, y, 1 - y)
    lo, hi = bootstrap_diff_ci(y, a, b)
    true = np.mean(b == y) - np.mean(a == y)
    assert lo <= true <= hi


def test_score_and_ece():
    y = np.array([0, 1, 1, 0])
    assert score(y, np.array([0.1, 0.9, 0.8, 0.2]))["accuracy"] == 1.0
    assert expected_calibration_error(y, np.array([0.0, 1.0, 1.0, 0.0])) == pytest.approx(0.0)


def test_shortcut_rule():
    texts = pd.Series(["X (Reuters) - hi", "no source here"])
    assert shortcut_rule(texts).tolist() == [0.0, 1.0]


# ------------------------------------------------------------------ end to end


def test_run_experiment_end_to_end(tmp_path):
    result = run_experiment(
        _synthetic(600),
        PROTOCOLS["clean"],
        seed=0,
        out_dir=tmp_path,
        n_estimators=10,
        log=lambda *_: None,
    )
    names = {r["name"] for r in result["adjudicators"]}
    assert names == set(ADJUDICATORS)
    assert any(r["kind"] == "leave_one_out" for r in result["ablation"])
    assert (tmp_path / "runs" / "clean_seed0.json").exists()


def test_reference_model_is_compared(tmp_path):
    result = run_experiment(
        _synthetic(600),
        PROTOCOLS["dedup"],
        seed=0,
        out_dir=tmp_path,
        n_estimators=10,
        log=lambda *_: None,
    )
    names = [r["name"] for r in result["reference"]]
    assert names[0].startswith("linear_text") and "stacking (4 agents + linear_text)" in names
