"""Adjudicators: how agent opinions become one decision.

Every adjudicator receives a dict ``{agent_name: P(fake) array}`` and returns P(fake).
Anything that needs tuning is fitted on the *validation* split, never on test data.

- passthrough   final = ML agent. This is what v1 evaluated, so parity was guaranteed.
- majority      one vote per agent; ties go to the ML agent.
- soft_vote     average of probabilities.
- weighted      average weighted by each agent's validation skill (accuracy - 0.5).
- stacking      logistic regression on agents' log-odds, trained on validation predictions.
- gated         ML decides unless it is unsure (confidence below a validation-tuned
                threshold); then the average of the other agents decides.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

Probs = dict[str, np.ndarray]


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Adjudicator:
    name = "base"
    needs_validation = False

    def fit(self, probs: Probs, y: np.ndarray) -> Adjudicator:
        return self

    def predict_proba(self, probs: Probs) -> np.ndarray:
        raise NotImplementedError

    def describe(self) -> dict:
        return {}


class Passthrough(Adjudicator):
    name = "passthrough"

    def __init__(self, leader: str = "ml"):
        self.leader = leader

    def predict_proba(self, probs):
        return probs[self.leader]


class Majority(Adjudicator):
    name = "majority"

    def __init__(self, tie_breaker: str = "ml"):
        self.tie_breaker = tie_breaker

    def predict_proba(self, probs):
        votes = np.mean([p >= 0.5 for p in probs.values()], axis=0)
        tie = np.isclose(votes, 0.5)
        breaker = probs.get(self.tie_breaker, next(iter(probs.values())))
        return np.where(tie, breaker, votes)


class SoftVote(Adjudicator):
    name = "soft_vote"

    def predict_proba(self, probs):
        return np.mean(list(probs.values()), axis=0)


class Weighted(Adjudicator):
    name = "weighted"
    needs_validation = True

    def fit(self, probs, y):
        skill = {k: max(np.mean((p >= 0.5) == y) - 0.5, 0.0) for k, p in probs.items()}
        total = sum(skill.values()) or 1.0
        self.weights = {k: v / total for k, v in skill.items()}
        return self

    def predict_proba(self, probs):
        return sum(self.weights[k] * p for k, p in probs.items())

    def describe(self):
        return {"weights": {k: round(v, 4) for k, v in self.weights.items()}}


class Stacking(Adjudicator):
    name = "stacking"
    needs_validation = True

    def __init__(self, C: float = 1.0):
        self.C = C

    def _X(self, probs):
        return np.column_stack([_logit(probs[k]) for k in self.order])

    def fit(self, probs, y):
        self.order = sorted(probs)
        self.model = LogisticRegression(C=self.C, max_iter=1000).fit(self._X(probs), y)
        return self

    def predict_proba(self, probs):
        return self.model.predict_proba(self._X(probs))[:, 1]

    def describe(self):
        return {
            "coefficients": dict(
                zip(self.order, np.round(self.model.coef_[0], 4).tolist(), strict=True)
            )
        }


class Gated(Adjudicator):
    """ML leads; when its confidence |2p-1| is below tau, the other agents decide."""

    name = "gated"
    needs_validation = True

    def __init__(self, leader: str = "ml", taus=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)):
        self.leader, self.taus, self.tau = leader, taus, 0.0

    def _combine(self, probs, tau):
        lead = probs[self.leader]
        others = [p for k, p in probs.items() if k != self.leader]
        if not others:
            return lead
        unsure = np.abs(2 * lead - 1) < tau
        return np.where(unsure, np.mean(others, axis=0), lead)

    def fit(self, probs, y):
        scores = [(np.mean((self._combine(probs, t) >= 0.5) == y), -t) for t in self.taus]
        self.tau = -max(scores)[1]  # best accuracy; ties -> smallest tau (least intervention)
        return self

    def predict_proba(self, probs):
        return self._combine(probs, self.tau)

    def describe(self):
        return {"tau": self.tau}


ADJUDICATORS = {
    cls.name: cls for cls in (Passthrough, Majority, SoftVote, Weighted, Stacking, Gated)
}
