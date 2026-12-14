"""Leakage control: duplicate removal and source-cue stripping for the ISOT dataset.

ISOT's two classes come from different sources (Reuters vs. sites flagged by PolitiFact),
so formatting and attribution leak the label. Each rule below removes one such cue and is
applied identically to both classes. The audit (``python -m fnd2 audit``) shows why each
rule exists.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class CueRule:
    name: str
    pattern: re.Pattern
    replacement: str = " "
    why: str = ""


def _r(p: str, flags: int = re.IGNORECASE) -> re.Pattern:
    return re.compile(p, flags)


# Order matters: dateline before the generic "Reuters" rule, embeds before URLs/handles.
CUE_RULES: list[CueRule] = [
    CueRule(
        "reuters_dateline",
        _r(r"^\s*[^\n]{0,120}?\(\s*Reuters\s*\)\s*[-–—]+\s*"),
        " ",
        "real articles open with a 'CITY (Reuters) -' dateline",
    ),
    CueRule(
        "reuters_token",
        _r(r"\breuters\b"),
        " ",
        "the agency name itself identifies the real class",
    ),
    CueRule(
        "tweet_embed",
        _r(r"(?:pic\.twitter\.com/\S+)|(?:—\s*[^\n()]{0,60}\(@\w+\)\s*\w+\s+\d{1,2},\s*\d{4})"),
        " ",
        "embedded tweets only occur in fake articles",
    ),
    CueRule("url", _r(r"(?:https?://|www\.)\S+"), " ", "links appear almost only in fake articles"),
    CueRule(
        "short_link",
        _r(r"\b[\w-]+\.(?:ly|co|gl|me|tv|com|org|net)/\S*"),
        " ",
        "bare short links such as bit.ly/...",
    ),
    CueRule("handle", _r(r"@\w+"), " ", "twitter handles appear almost only in fake articles"),
    CueRule(
        "image_credit",
        _r(
            r"(?:featured\s+)?(?:image|photo|screenshot|screen\s*capture|video)s?\s+(?:via|by|credit|from)"
            r"\s*:?\s*[^\n.]{0,80}(?:\.|$)"
        ),
        " ",
        "'Featured image via' / 'Photo by ... Getty Images' only in fake",
    ),
    CueRule("getty", _r(r"getty\s+images"), " ", "photo-agency credits (fake only)"),
    CueRule(
        "site_branding",
        _r(r"\b21st\s+century\s+wire\b|\b21wire(?:\.tv)?\b"),
        " ",
        "outlet branding (fake only)",
    ),
    CueRule(
        "read_more",
        _r(r"\b(?:read\s+more|continue\s+reading|h/t|hat\s+tip)\s*:?[^\n.]{0,80}"),
        " ",
        "blog-style footers (fake only)",
    ),
    CueRule(
        "apostrophes",
        _r(r"[’‘'`]"),
        " ",
        "scraping stripped apostrophes from most fake text ('don t'); normalise both classes",
    ),
]

_WS = re.compile(r"\s+")


def strip_source_cues(text: str, rules: list[CueRule] | None = None) -> str:
    for rule in rules or CUE_RULES:
        text = rule.pattern.sub(rule.replacement, text)
    return _WS.sub(" ", text).strip()


def normalise_for_dedup(text: str) -> str:
    """Case/whitespace-insensitive key so trivially different copies count as duplicates."""
    return _WS.sub(" ", str(text).lower()).strip()


def deduplicate(
    df: pd.DataFrame, text_col: str = "text", label_col: str = "label", min_chars: int = 1
) -> tuple[pd.DataFrame, dict]:
    """Drop empty texts, texts seen under both labels, and duplicate texts (keep first)."""
    report = {"input_rows": len(df)}
    key = df[text_col].fillna("").map(normalise_for_dedup)
    empty = key.str.len() < min_chars
    report["dropped_empty"] = int(empty.sum())
    df, key = df[~empty], key[~empty]

    labels_per_text = df.groupby(key)[label_col].nunique()
    conflicting = key.map(labels_per_text) > 1
    report["dropped_conflicting_label"] = int(conflicting.sum())
    df, key = df[~conflicting], key[~conflicting]

    dup = key.duplicated(keep="first")
    report["dropped_duplicates"] = int(dup.sum())
    df = df[~dup].reset_index(drop=True)
    report["output_rows"] = len(df)
    return df, report
