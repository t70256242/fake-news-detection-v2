"""Agents. Each one sees the article through its own lens, learns from training data, and
returns P(fake). Unlike v1, every agent's output can change the final decision.

- MLAgent          TF-IDF (1-2 grams, 10k features) + Random Forest: exactly the v1 baseline.
- LinguisticAgent  writing style: capitals, exclamations, questions, pronouns, sentence shape.
- StatisticalAgent text statistics: length, vocabulary richness, word length, digits.
- EvidenceAgent    attribution and sourcing: quotes, "said"/"according to", dates, numbers,
                   hedges and clickbait phrasing.

The three feature agents use a scaled logistic regression, so their reasoning can be read
from the coefficients (see ``explain``).
"""

from __future__ import annotations

import math
import re
import time
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class Agent(ABC):
    name: str

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.fit_seconds = 0.0
        self.predict_seconds_per_1k = 0.0

    @abstractmethod
    def _fit(self, texts: pd.Series, y: np.ndarray) -> None: ...

    @abstractmethod
    def _proba(self, texts: pd.Series) -> np.ndarray: ...

    def fit(self, texts: pd.Series, y: np.ndarray) -> Agent:
        t0 = time.perf_counter()
        self._fit(texts, np.asarray(y))
        self.fit_seconds = time.perf_counter() - t0
        return self

    def predict_proba(self, texts: pd.Series) -> np.ndarray:
        """P(fake) for each text."""
        t0 = time.perf_counter()
        p = self._proba(texts)
        self.predict_seconds_per_1k = (time.perf_counter() - t0) / max(len(texts), 1) * 1000
        return np.clip(p, 1e-6, 1 - 1e-6)


class MLAgent(Agent):
    name = "ml"

    def __init__(self, seed: int = 0, n_estimators: int = 100, max_features: int = 10_000):
        super().__init__(seed)
        self.vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), min_df=2)
        self.model = RandomForestClassifier(n_estimators=n_estimators, n_jobs=-1, random_state=seed)

    def _fit(self, texts, y):
        self.model.fit(self.vectorizer.fit_transform(texts), y)

    def _proba(self, texts):
        return self.model.predict_proba(self.vectorizer.transform(texts))[:, 1]


class LinearTextModel(Agent):
    """TF-IDF + logistic regression: a *stronger single-model reference*, not one of the four
    agents. Used to check whether the multi-agent system beats a better single model, not
    only the v1 Random Forest."""

    name = "linear_text"

    def __init__(self, seed: int = 0, C: float = 4.0, max_features: int = 10_000):
        super().__init__(seed)
        self.vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), min_df=2)
        self.model = LogisticRegression(C=C, max_iter=2000, random_state=seed)

    def _fit(self, texts, y):
        self.model.fit(self.vectorizer.fit_transform(texts), y)

    def _proba(self, texts):
        return self.model.predict_proba(self.vectorizer.transform(texts))[:, 1]


# ---------------------------------------------------------------- hand-crafted feature agents
_WORD = re.compile(r"[A-Za-z]+")
_SENT = re.compile(r"[.!?]+(?:\s|$)")


def _words(text: str) -> list[str]:
    return _WORD.findall(text)


def _per_k(count: float, n: int, k: int = 1000) -> float:
    return k * count / max(n, 1)


class FeatureAgent(Agent):
    """Hand-crafted features -> standardised logistic regression."""

    feature_names: list[str]

    def __init__(self, seed: int = 0, C: float = 1.0):
        super().__init__(seed)
        self.model = make_pipeline(
            StandardScaler(), LogisticRegression(C=C, max_iter=2000, random_state=seed)
        )

    @abstractmethod
    def features(self, text: str) -> list[float]: ...

    def matrix(self, texts: pd.Series) -> np.ndarray:
        return np.array([self.features(t) for t in texts], dtype=float)

    def _fit(self, texts, y):
        self.model.fit(self.matrix(texts), y)

    def _proba(self, texts):
        return self.model.predict_proba(self.matrix(texts))[:, 1]

    def explain(self) -> pd.DataFrame:
        """Standardised coefficients: positive pushes towards 'fake'."""
        coef = self.model[-1].coef_[0]
        return (
            pd.DataFrame({"feature": self.feature_names, "weight_towards_fake": coef})
            .sort_values("weight_towards_fake", key=abs, ascending=False)
            .reset_index(drop=True)
        )


class LinguisticAgent(FeatureAgent):
    name = "linguistic"
    feature_names = [
        "uppercase_char_ratio",
        "all_caps_words_per_1k",
        "exclamations_per_1k_chars",
        "questions_per_1k_chars",
        "first_person_per_1k_words",
        "second_person_per_1k_words",
        "mean_sentence_words",
        "sentence_words_std",
        "ellipses_per_1k_chars",
    ]
    _FIRST = {"i", "me", "my", "we", "our", "us"}
    _SECOND = {"you", "your", "yours"}

    def features(self, text: str) -> list[float]:
        n_chars = len(text)
        words = _words(text)
        n = len(words)
        lower = [w.lower() for w in words]
        sents = [s for s in _SENT.split(text) if s.strip()]
        lens = [len(_words(s)) for s in sents] or [0]
        letters = sum(c.isalpha() for c in text)
        return [
            sum(c.isupper() for c in text) / max(letters, 1),
            _per_k(sum(1 for w in words if len(w) > 1 and w.isupper()), n),
            _per_k(text.count("!"), n_chars),
            _per_k(text.count("?"), n_chars),
            _per_k(sum(w in self._FIRST for w in lower), n),
            _per_k(sum(w in self._SECOND for w in lower), n),
            float(np.mean(lens)),
            float(np.std(lens)),
            _per_k(text.count("..."), n_chars),
        ]


class StatisticalAgent(FeatureAgent):
    name = "statistical"
    feature_names = [
        "log_words",
        "log_sentences",
        "type_token_ratio_first300",
        "hapax_ratio_first300",
        "mean_word_length",
        "long_word_ratio",
        "digit_char_ratio",
        "punctuation_per_1k_chars",
    ]

    def features(self, text: str) -> list[float]:
        words = _words(text)
        n = len(words)
        head = [w.lower() for w in words[:300]]  # fixed window: TTR is length-sensitive
        counts: dict[str, int] = {}
        for w in head:
            counts[w] = counts.get(w, 0) + 1
        return [
            math.log1p(n),
            math.log1p(len([s for s in _SENT.split(text) if s.strip()])),
            len(counts) / max(len(head), 1),
            sum(1 for c in counts.values() if c == 1) / max(len(head), 1),
            float(np.mean([len(w) for w in words])) if words else 0.0,
            sum(len(w) >= 9 for w in words) / max(n, 1),
            sum(c.isdigit() for c in text) / max(len(text), 1),
            _per_k(sum(c in ',;:()-—"' for c in text), len(text)),
        ]


class EvidenceAgent(FeatureAgent):
    name = "evidence"
    feature_names = [
        "quote_marks_per_1k_words",
        "attribution_verbs_per_1k",
        "according_to_per_1k",
        "official_sources_per_1k",
        "weekday_mentions_per_1k",
        "numbers_per_1k",
        "percentages_per_1k",
        "hedges_per_1k",
        "clickbait_per_1k",
    ]
    _ATTR = re.compile(r"\b(?:said|says|told|stated|announced|added|confirmed|denied)\b", re.I)
    _ACC = re.compile(r"\baccording to\b", re.I)
    _OFFICIAL = re.compile(
        r"\b(?:spokes(?:man|woman|person)|official|officials|ministry|minister|statement|"
        r"agency|department|court|police)\b",
        re.I,
    )
    _DAY = re.compile(r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.I)
    _NUM = re.compile(r"\b\d[\d,.]*\b")
    _PCT = re.compile(r"\d\s*(?:%|percent\b)", re.I)
    _HEDGE = re.compile(
        r"\b(?:reportedly|allegedly|apparently|rumou?red|supposedly|claims?)\b", re.I
    )
    _CLICK = re.compile(
        r"\b(?:watch|breaking|shocking|you won|must see|exposed|destroys?|slams?|epic|insane|"
        r"hilarious|unbelievable|bombshell)\b",
        re.I,
    )

    def features(self, text: str) -> list[float]:
        n = len(_words(text))
        return [
            _per_k(text.count('"') + text.count("“") + text.count("”"), n),
            _per_k(len(self._ATTR.findall(text)), n),
            _per_k(len(self._ACC.findall(text)), n),
            _per_k(len(self._OFFICIAL.findall(text)), n),
            _per_k(len(self._DAY.findall(text)), n),
            _per_k(len(self._NUM.findall(text)), n),
            _per_k(len(self._PCT.findall(text)), n),
            _per_k(len(self._HEDGE.findall(text)), n),
            _per_k(len(self._CLICK.findall(text)), n),
        ]


AGENT_CLASSES: dict[str, type[Agent]] = {
    a.name: a for a in (MLAgent, LinguisticAgent, StatisticalAgent, EvidenceAgent)
}
