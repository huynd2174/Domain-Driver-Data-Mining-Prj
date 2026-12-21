"""Tag parsing, label-space construction and binarisation.

Each article carries ~20 free-text keyword tags written by editors. The raw
tag space is very large (six figures) and long-tailed, so models are trained
on the ``top_k`` most frequent tags *of the training split only*. Building the
vocabulary on the full dataset (as the 2024 notebooks did) leaks test-label
information into model selection.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

from .text import clean_text


def normalize_tag(tag: str) -> str:
    """Normalise one tag with the same cleaning used for article text."""
    return clean_text(tag)


def parse_tags(raw: str) -> List[str]:
    """Split a comma-separated tag string into unique normalised tags (order kept)."""
    if not isinstance(raw, str):
        return []
    seen, out = set(), []
    for t in raw.split(","):
        n = normalize_tag(t)
        if n and n not in seen:
            seen.add(n)
            out.append(n)
    return out


def tag_frequencies(tag_lists: Iterable[Sequence[str]]) -> Counter:
    c: Counter = Counter()
    for tags in tag_lists:
        c.update(tags)
    return c


def build_vocab(tag_lists: Iterable[Sequence[str]], top_k: int, min_freq: int = 2) -> List[str]:
    """Most frequent ``top_k`` tags with at least ``min_freq`` occurrences (ties broken alphabetically)."""
    freq = tag_frequencies(tag_lists)
    items = sorted(((t, n) for t, n in freq.items() if n >= min_freq), key=lambda x: (-x[1], x[0]))
    return [t for t, _ in items[:top_k]]


def binarize(tag_lists: Sequence[Sequence[str]], vocab: Sequence[str]) -> sp.csr_matrix:
    """Sparse indicator matrix (n_docs x len(vocab)); out-of-vocabulary tags are dropped."""
    index: Dict[str, int] = {t: i for i, t in enumerate(vocab)}
    rows, cols = [], []
    for r, tags in enumerate(tag_lists):
        for t in tags:
            j = index.get(t)
            if j is not None:
                rows.append(r)
                cols.append(j)
    data = np.ones(len(rows), dtype=np.int8)
    return sp.csr_matrix((data, (rows, cols)), shape=(len(tag_lists), len(vocab)), dtype=np.int8)


def coverage(tag_lists: Sequence[Sequence[str]], vocab: Sequence[str]) -> Tuple[float, float]:
    """Return (share of gold tags inside vocab, share of docs with >=1 in-vocab tag).

    The first number is the recall ceiling for any model restricted to ``vocab``.
    """
    vs = set(vocab)
    total = sum(len(t) for t in tag_lists)
    inside = sum(sum(1 for x in t if x in vs) for t in tag_lists)
    docs = sum(1 for t in tag_lists if any(x in vs for x in t))
    return (inside / total if total else 0.0, docs / len(tag_lists) if tag_lists else 0.0)


def cooccurrence(Y: sp.csr_matrix) -> np.ndarray:
    """Dense label co-occurrence counts (use on a small label subset)."""
    Y = Y.astype(np.int32)
    return (Y.T @ Y).toarray()
