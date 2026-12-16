"""Tag scorers. Every model returns a dense ``float32`` score matrix
(n_docs x n_labels) so that one shared decision layer (threshold or top-k,
tuned on validation data) can be applied to all of them.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import scipy.sparse as sp
from sklearn.multiclass import OneVsRestClassifier


class PopularityRanker:
    """Dummy baseline: every article gets the same score = label prevalence in train."""

    name = "Popularity (dummy)"

    def fit(self, X, Y: sp.csr_matrix):
        self.prior_ = np.asarray(Y.mean(axis=0)).ravel().astype(np.float32)
        return self

    def score(self, X) -> np.ndarray:
        n = X.shape[0]
        return np.broadcast_to(self.prior_, (n, self.prior_.size)).copy()


class OvRLinear:
    """One-vs-Rest wrapper around a scikit-learn binary classifier.

    Uses ``predict_proba`` when available (NB, LR) and ``decision_function``
    otherwise (LinearSVC). Scores are only compared within a model, so their
    scale does not matter for the threshold/top-k decision layer.
    """

    def __init__(self, estimator, name: str, n_jobs: int = -1):
        self.estimator = estimator
        self.name = name
        self.n_jobs = n_jobs

    def fit(self, X, Y: sp.csr_matrix):
        self.clf_ = OneVsRestClassifier(self.estimator, n_jobs=self.n_jobs)
        self.clf_.fit(X, Y)
        return self

    def score(self, X) -> np.ndarray:
        if hasattr(self.clf_, "predict_proba") and hasattr(self.estimator, "predict_proba"):
            s = self.clf_.predict_proba(X)
        else:
            s = self.clf_.decision_function(X)
        return np.asarray(s, dtype=np.float32)


class KNNTagger:
    """Similarity-weighted tag voting over the k nearest training articles.

    ``score(doc, tag) = sum_{n in N_k(doc)} sim(doc, n)^p * y(n, tag) / sum sim^p``

    With L2-normalised TF-IDF the cosine similarity is a sparse dot product, so
    the model needs no training and scales to any number of labels. It is the
    classic strong baseline for extreme multi-label tagging.
    """

    name = "kNN tag voting"

    def __init__(self, k: int = 30, power: float = 2.0, batch: int = 512):
        self.k, self.power, self.batch = k, power, batch

    def fit(self, X: sp.csr_matrix, Y: sp.csr_matrix):
        self.X_ = X.tocsr().astype(np.float32)
        self.Y_ = Y.tocsr().astype(np.float32)
        return self

    def neighbors(self, X: sp.csr_matrix, exclude_self: bool = False):
        """Yield (row_slice, idx, sims) batches of top-k neighbours."""
        X = X.tocsr().astype(np.float32)
        XT = self.X_.T.tocsc()
        for start in range(0, X.shape[0], self.batch):
            stop = min(start + self.batch, X.shape[0])
            S = (X[start:stop] @ XT).toarray()
            if exclude_self:
                S[np.arange(stop - start), np.arange(start, stop)] = -1.0
            k = min(self.k, S.shape[1])
            idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
            sims = np.take_along_axis(S, idx, axis=1)
            yield slice(start, stop), idx, np.clip(sims, 0, None)

    def score(self, X: sp.csr_matrix) -> np.ndarray:
        out = np.zeros((X.shape[0], self.Y_.shape[1]), dtype=np.float32)
        for sl, idx, sims in self.neighbors(X):
            w = sims ** self.power
            w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-9)
            n = idx.shape[0]
            W = sp.csr_matrix((w.ravel(), idx.ravel(), np.arange(0, n * idx.shape[1] + 1, idx.shape[1])),
                              shape=(n, self.Y_.shape[0]))
            out[sl] = (W @ self.Y_).toarray()
        return out


class LexicalTagger:
    """Extractive scorer: does the tag string appear in the article?

    For each vocabulary tag we learn on the training split how often the tag is
    actually assigned when its string occurs in the text (a smoothed precision).
    ``score(doc, tag) = P(tag assigned | tag occurs in doc)`` if the tag occurs,
    else 0. This exploits the fact that most editor tags are named entities or
    phrases copied from the article.
    """

    name = "Lexical match"

    def __init__(self, vocab: Sequence[str], alpha: float = 1.0, beta: float = 2.0, max_n: int = 6):
        self.vocab = list(vocab)
        self.alpha, self.beta = alpha, beta
        self.index = {t: i for i, t in enumerate(self.vocab)}
        self.max_n = min(max_n, max((len(t.split()) for t in self.vocab), default=1))
        # lengths of tags starting with each first syllable -> only those n-grams are looked up
        self.starts: Dict[str, List[int]] = {}
        for t in self.vocab:
            parts = t.split()
            if len(parts) <= self.max_n:
                self.starts.setdefault(parts[0], set()).add(len(parts))
        self.starts = {k: sorted(v) for k, v in self.starts.items()}

    def _present(self, texts: Sequence[str]) -> sp.csr_matrix:
        rows, cols = [], []
        idx, starts = self.index, self.starts
        for r, text in enumerate(texts):
            toks = text.split()
            found = set()
            L = len(toks)
            for i, tok in enumerate(toks):
                lens = starts.get(tok)
                if not lens:
                    continue
                for n in lens:
                    if i + n <= L:
                        j = idx.get(tok if n == 1 else " ".join(toks[i:i + n]))
                        if j is not None:
                            found.add(j)
            rows.extend([r] * len(found))
            cols.extend(found)
        return sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                             shape=(len(texts), len(self.vocab)))

    def fit(self, texts: Sequence[str], Y: sp.csr_matrix):
        P = self._present(texts)
        occurs = np.asarray(P.sum(axis=0)).ravel()
        hit = np.asarray(P.multiply(Y.astype(np.float32)).sum(axis=0)).ravel()
        self.precision_ = ((hit + self.alpha) / (occurs + self.alpha + self.beta)).astype(np.float32)
        self.occurs_, self.hits_ = occurs, hit
        return self

    def score(self, texts: Sequence[str]) -> np.ndarray:
        P = self._present(texts)
        return P.multiply(self.precision_[None, :]).toarray().astype(np.float32)


def blend(scores: Sequence[np.ndarray], weights: Sequence[float]) -> np.ndarray:
    """Weighted sum of score matrices (each assumed to be on a [0, 1] scale)."""
    out = np.zeros_like(scores[0])
    for s, w in zip(scores, weights):
        if w:
            out += np.float32(w) * s
    return out


def timed(fn, *args, **kwargs):
    t0 = time.perf_counter()
    res = fn(*args, **kwargs)
    return res, time.perf_counter() - t0
