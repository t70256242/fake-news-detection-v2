"""Metrics, paired significance tests and error accounting."""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    pred = (p >= 0.5).astype(int)
    conf = np.where(pred == 1, p, 1 - p)
    edges = np.linspace(0.5, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf >= lo) & ((conf < hi) | (hi == 1.0))
        if m.any():
            ece += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(ece)


def score(y: np.ndarray, p: np.ndarray) -> dict:
    pred = (p >= 0.5).astype(int)
    out = {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "errors": int((pred != y).sum()),
        "brier": brier_score_loss(y, p),
        "ece": expected_calibration_error(y, p),
    }
    out["roc_auc"] = roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan")
    return out


def mcnemar(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Exact McNemar test on the discordant pairs between two systems on the same items."""
    a_ok, b_ok = pred_a == y, pred_b == y
    fixed = int((~a_ok & b_ok).sum())  # A wrong, B right
    broken = int((a_ok & ~b_ok).sum())  # A right, B wrong
    n = fixed + broken
    p = 1.0 if n == 0 else binomtest(fixed, n, 0.5).pvalue
    return {
        "fixed": fixed,
        "broken": broken,
        "changed": int((pred_a != pred_b).sum()),
        "p_value": p,
    }


def bootstrap_diff_ci(y, pred_a, pred_b, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Paired bootstrap 95% CI for accuracy(B) - accuracy(A)."""
    rng = np.random.default_rng(seed)
    diff = (pred_b == y).astype(float) - (pred_a == y).astype(float)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    boots = diff[idx].mean(axis=1)
    return float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))
