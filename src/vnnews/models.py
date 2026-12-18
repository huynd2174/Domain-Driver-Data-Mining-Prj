"""Tag scorers. Every model returns a dense ``float32`` score matrix
(n_docs x n_labels) so that one shared decision layer (threshold or top-k,
tuned on validation data) can be applied to all of them.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import scipy.sparse as sp


class PopularityRanker:
    """Dummy baseline: every article gets the same score = label prevalence in train."""

    name = "Popularity (dummy)"

    def fit(self, X, Y: sp.csr_matrix):
        self.prior_ = np.asarray(Y.mean(axis=0)).ravel().astype(np.float32)
        return self

    def score(self, X) -> np.ndarray:
        n = X.shape[0]
        return np.broadcast_to(self.prior_, (n, self.prior_.size)).copy()


def _ovr_chunk(estimator, X, Y_cols, evals):
    """Fit one binary estimator per label column and return only their scores (float32)."""
    from sklearn.base import clone
    outs = [np.zeros((E.shape[0], Y_cols.shape[1]), dtype=np.float32) for E in evals]
    for j in range(Y_cols.shape[1]):
        y = Y_cols[:, j].toarray().ravel()
        if y.min() == y.max():                    # label constant in train: constant score
            for o in outs:
                o[:, j] = float(y[0])
            continue
        est = clone(estimator).fit(X, y)
        for o, E in zip(outs, evals):
            if hasattr(est, "predict_proba"):
                o[:, j] = est.predict_proba(E)[:, 1]
            else:
                o[:, j] = est.decision_function(E)
    return outs


class OvRLinear:
    """Memory-light One-vs-Rest: trains one binary classifier per tag in parallel
    chunks and keeps only the score columns, never the thousands of fitted models.

    ``OneVsRestClassifier`` keeps every estimator; with 6,704 tags x 100k features
    the coefficient arrays alone need tens of GB (a Kaggle CPU kernel ran out of
    memory). Scores are identical: ``predict_proba[:, 1]`` when the estimator has
    it (NB, LR), ``decision_function`` otherwise (SGD, LinearSVC), so the 2024
    ``predict()`` rule equals threshold 0.5 / 0 respectively.
    """

    def __init__(self, estimator, name: str, n_jobs: int = -1, chunk: int = 64):
        self.estimator = estimator
        self.name = name
        self.n_jobs = n_jobs
        self.chunk = chunk

    def fit_score(self, X, Y: sp.csr_matrix, evals: Sequence) -> List[np.ndarray]:
        from joblib import Parallel, delayed
        Yc = Y.tocsc()
        bounds = [(a, min(a + self.chunk, Yc.shape[1])) for a in range(0, Yc.shape[1], self.chunk)]
        parts = Parallel(n_jobs=self.n_jobs)(
            delayed(_ovr_chunk)(self.estimator, X, Yc[:, a:b], list(evals)) for a, b in bounds)
        return [np.hstack([p[i] for p in parts]) for i in range(len(evals))]

    # fit/score API for small problems and tests (keeps the training data, not the models)
    def fit(self, X, Y: sp.csr_matrix):
        self.X_, self.Y_ = X, Y
        return self

    def score(self, X) -> np.ndarray:
        return self.fit_score(self.X_, self.Y_, [X])[0]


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


class SigmoidCalibrator:
    """Map unbounded scores (e.g. LinearSVC decision values) to [0, 1] with one
    global Platt sigmoid, fitted on validation (score, label) cells.

    All positive cells and a random sample of negatives are used; negatives are
    re-weighted so the fitted probabilities stay on the original base rate.
    """

    def __init__(self, n_neg: int = 200_000, seed: int = 42):
        self.n_neg, self.seed = n_neg, seed
        self.a_, self.b_ = 1.0, 0.0

    def fit(self, S: np.ndarray, Y: sp.csr_matrix) -> "SigmoidCalibrator":
        from sklearn.linear_model import LogisticRegression

        Yd = sp.csr_matrix(Y).toarray().astype(bool)
        pos = S[Yd]
        neg_all = S[~Yd]
        rng = np.random.default_rng(self.seed)
        neg = neg_all if neg_all.size <= self.n_neg else rng.choice(neg_all, size=self.n_neg, replace=False)
        w_neg = neg_all.size / max(neg.size, 1)
        x = np.concatenate([pos, neg]).astype(np.float64)[:, None]
        y = np.concatenate([np.ones(pos.size), np.zeros(neg.size)])
        w = np.concatenate([np.ones(pos.size), np.full(neg.size, w_neg)])
        lr = LogisticRegression(C=1e4).fit(x, y, sample_weight=w)
        self.a_, self.b_ = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return self

    def transform(self, S: np.ndarray) -> np.ndarray:
        z = np.clip(self.a_ * S.astype(np.float64) + self.b_, -50, 50)
        return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)
