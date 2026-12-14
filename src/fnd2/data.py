"""Loading ISOT and building the evaluation protocols (what gets split, and how)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from fnd2.cleaning import deduplicate, strip_source_cues

FAKE, REAL = 1, 0


def load_isot(raw_dir: str | Path) -> pd.DataFrame:
    """Fake.csv + True.csv -> columns: text, label (1 = fake, 0 = real), title, subject, date."""
    raw_dir = Path(raw_dir)
    fake = pd.read_csv(raw_dir / "Fake.csv")
    real = pd.read_csv(raw_dir / "True.csv")
    fake["label"], real["label"] = FAKE, REAL
    df = pd.concat([fake, real], ignore_index=True)
    df["text"] = df["text"].fillna("").astype(str)
    return df[["text", "label", "title", "subject", "date"]]


@dataclass(frozen=True)
class Protocol:
    name: str
    description: str
    dedup: bool
    strip_cues: bool
    test_size: float = 0.2
    val_size: float = 0.1  # fraction of the whole dataset; 0 = no validation split
    fixed_seed: int | None = None  # v1 used one fixed split


PROTOCOLS: dict[str, Protocol] = {
    "v1": Protocol(
        "v1",
        "Dissertation protocol: raw text, duplicates kept, 80/20 split with seed 42",
        dedup=False,
        strip_cues=False,
        val_size=0.0,
        fixed_seed=42,
    ),
    "dedup": Protocol(
        "dedup",
        "Empty and duplicate texts removed before a 70/10/20 split",
        dedup=True,
        strip_cues=False,
    ),
    "clean": Protocol(
        "clean",
        "Deduplicated and source cues stripped (Reuters dateline, image credits, embeds, URLs...)",
        dedup=True,
        strip_cues=True,
    ),
}


@dataclass
class Split:
    protocol: Protocol
    seed: int
    train: pd.DataFrame
    val: pd.DataFrame | None
    test: pd.DataFrame
    prep_report: dict


def prepare(df: pd.DataFrame, protocol: Protocol) -> tuple[pd.DataFrame, dict]:
    report: dict = {"protocol": protocol.name}
    # Strip cues *before* deduplicating: two articles that differ only in a credit line
    # become identical once cleaned, and must not end up on both sides of the split.
    if protocol.strip_cues:
        df = df.assign(text=df["text"].map(strip_source_cues))
    if protocol.dedup:
        df, dedup_report = deduplicate(df)
        report.update(dedup_report)
    report["rows"] = len(df)
    return df, report


def make_split(df: pd.DataFrame, protocol: Protocol, seed: int) -> Split:
    """Stratified train/val/test split. Deduplication happens *before* splitting."""
    data, report = prepare(df, protocol)
    seed = protocol.fixed_seed if protocol.fixed_seed is not None else seed
    train_val, test = train_test_split(
        data, test_size=protocol.test_size, random_state=seed, stratify=data["label"]
    )
    val = None
    if protocol.val_size > 0:
        val_frac = protocol.val_size / (1 - protocol.test_size)
        train, val = train_test_split(
            train_val, test_size=val_frac, random_state=seed, stratify=train_val["label"]
        )
    else:
        train = train_val
    report |= {
        "train": len(train),
        "val": 0 if val is None else len(val),
        "test": len(test),
        "test_fake": int((test["label"] == FAKE).sum()),
        "test_real": int((test["label"] == REAL).sum()),
        "train_test_text_overlap": int(np.isin(test["text"].values, train["text"].values).sum()),
    }
    return Split(protocol, seed, train, val, test, report)
