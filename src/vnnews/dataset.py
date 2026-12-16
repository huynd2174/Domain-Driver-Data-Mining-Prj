"""Data-quality checks, de-duplication and leakage-safe splitting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np
import pandas as pd

from .labels import parse_tags
from .text import clean_text, fingerprint, word_count


@dataclass
class QualityReport:
    rows_raw: int
    missing_content: int
    missing_tags: int
    exact_duplicate_rows: int
    duplicate_content_groups: int
    rows_in_duplicate_content_groups: int
    conflicting_tag_groups: int
    short_docs_dropped: int
    rows_clean: int
    notes: Dict[str, str] = field(default_factory=dict)

    def as_frame(self) -> pd.DataFrame:
        d = {k: v for k, v in self.__dict__.items() if k != "notes"}
        return pd.DataFrame({"check": list(d), "value": list(d.values())})


def prepare(df: pd.DataFrame, min_words: int = 20, carry: tuple = ()) -> tuple[pd.DataFrame, QualityReport]:
    """Clean the raw training frame and return (clean_df, report).

    Steps
    1. drop rows with missing content or tags;
    2. compute a fingerprint of the *cleaned* content so that copies that differ
       only in whitespace, case or punctuation are grouped;
    3. merge each duplicate group into one row, taking the union of its tags
       (copies sometimes carry different tag lists, and keeping both would put
       the same text in train and test with different labels);
    4. drop boiler-plate stubs shorter than ``min_words`` cleaned words
       (e.g. "Mời quý vị và các bạn đón xem video dưới đây:").

    ``carry`` lists extra columns (e.g. the original ``preprocessed_content``)
    whose first value per duplicate group is kept.
    """
    rows_raw = len(df)
    miss_c = int(df["content"].isna().sum() + (df["content"].fillna("").str.strip() == "").sum())
    miss_t = int(df["tags"].isna().sum()) if "tags" in df else 0
    exact_dups = int(df.duplicated().sum())

    d = df.dropna(subset=["content", "tags"]).copy()
    d = d[d["content"].str.strip() != ""]
    d["text"] = d["content"].map(clean_text)
    d["fp"] = d["text"].map(lambda s: fingerprint(s))
    d["tag_list"] = d["tags"].map(parse_tags)

    grp_size = d.groupby("fp")["fp"].transform("size")
    dup_groups = int((d.groupby("fp").size() > 1).sum())
    rows_in_groups = int((grp_size > 1).sum())

    def _union(lists):
        seen, out = set(), []
        for tags in lists:
            for t in tags:
                if t not in seen:
                    seen.add(t)
                    out.append(t)
        return out

    conflicting = int(
        d[grp_size > 1].groupby("fp")["tag_list"].agg(lambda s: len({tuple(sorted(x)) for x in s}) > 1).sum()
    )
    merged = (
        d.groupby("fp", sort=False)
        .agg(content=("content", "first"), text=("text", "first"), tag_list=("tag_list", _union),
             **{c: (c, "first") for c in carry})
        .reset_index()
    )
    merged["n_words"] = merged["text"].map(word_count)
    short = merged["n_words"] < min_words
    clean = merged[~short].reset_index(drop=True)
    clean["n_tags"] = clean["tag_list"].map(len)

    report = QualityReport(
        rows_raw=rows_raw,
        missing_content=miss_c,
        missing_tags=miss_t,
        exact_duplicate_rows=exact_dups,
        duplicate_content_groups=dup_groups,
        rows_in_duplicate_content_groups=rows_in_groups,
        conflicting_tag_groups=conflicting,
        short_docs_dropped=int(short.sum()),
        rows_clean=len(clean),
    )
    return clean, report


def split(df: pd.DataFrame, val_size: float = 0.1, test_size: float = 0.1, seed: int = 42) -> pd.Series:
    """Random document-level split after de-duplication.

    Because duplicates were merged in :func:`prepare`, every fingerprint occurs
    once, so a plain shuffled split is already group-safe. Returns a Series of
    ``"train" | "val" | "test"`` aligned with ``df``.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(df))
    n_test = int(round(test_size * len(df)))
    n_val = int(round(val_size * len(df)))
    labels = np.array(["train"] * len(df), dtype=object)
    labels[order[:n_test]] = "test"
    labels[order[n_test:n_test + n_val]] = "val"
    return pd.Series(labels, index=df.index, name="split")
