"""Locate and load the article dataset on Kaggle or locally."""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

TRAIN_FILE = "articles_training.tsv"
TEST_FILE = "articles_testing.tsv"

# Search order: explicit env var, Kaggle input mount, repository data folders.
_DEFAULT_ROOTS = (
    os.environ.get("VNNEWS_DATA_DIR", ""),
    "/kaggle/input",
    "data/raw",
    "../data/raw",
    "data",
    "../data",
)


def find_file(name: str, roots: Iterable[str] = _DEFAULT_ROOTS, max_depth: int = 4) -> Optional[Path]:
    """Return the first file called ``name`` under any of ``roots``.

    Kaggle mounts datasets as ``/kaggle/input/<dataset-slug>/...`` so a shallow
    recursive search is needed; ``max_depth`` keeps it cheap.
    """
    for root in roots:
        if not root:
            continue
        base = Path(root)
        if not base.exists():
            continue
        if (base / name).is_file():
            return base / name
        base_depth = len(base.parts)
        for dirpath, dirnames, filenames in os.walk(base):
            if len(Path(dirpath).parts) - base_depth >= max_depth:
                dirnames[:] = []
            if name in filenames:
                return Path(dirpath) / name
    return None


def output_dir() -> Path:
    """Writable output folder: /kaggle/working/outputs on Kaggle, ./outputs locally."""
    base = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
    out = base / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    return out


def read_articles(path: Path | str, nrows: Optional[int] = None) -> pd.DataFrame:
    """Read a TSV of articles with columns ``content`` and (optionally) ``tags``.

    The files contain free text with stray quote characters, so the default
    C parser is tried first and the permissive Python parser with
    ``QUOTE_NONE`` is used as a fallback.
    """
    try:
        df = pd.read_csv(path, sep="\t", nrows=nrows, dtype=str)
    except pd.errors.ParserError:
        df = pd.read_csv(path, sep="\t", nrows=nrows, dtype=str, quoting=csv.QUOTE_NONE,
                         engine="python", on_bad_lines="skip")
    df.columns = [c.strip().lower() for c in df.columns]
    if "content" not in df.columns:
        raise ValueError(f"{path} has no 'content' column; columns are {list(df.columns)}")
    return df
