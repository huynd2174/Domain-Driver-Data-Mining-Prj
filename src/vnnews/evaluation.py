"""Decision rules, threshold tuning and multi-label metrics.

All tuning happens on the validation split; the test split is scored exactly
once with the selected rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn import metrics as skm


# ---------------------------------------------------------------- decisions
def predict_threshold(S: np.ndarray, t: float, min_one: bool = True) -> sp.csr_matrix:
    P = S >= t
    if min_one:
        empty = ~P.any(axis=1)
        if empty.any():
            P[np.where(empty)[0], S[empty].argmax(axis=1)] = True
    return sp.csr_matrix(P.astype(np.int8))


def predict_topk(S: np.ndarray, k: int) -> sp.csr_matrix:
    k = max(1, min(k, S.shape[1]))
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    n = S.shape[0]
    return sp.csr_matrix((np.ones(n * k, dtype=np.int8), idx.ravel(), np.arange(0, n * k + 1, k)),
                         shape=S.shape)


def _topk_order(S: np.ndarray, k: int) -> np.ndarray:
    """Column indices of the k highest scores per row, sorted descending (O(n*L) via argpartition)."""
    k = min(k, S.shape[1])
    part = np.argpartition(-S, k - 1, axis=1)[:, :k]
    sub = np.take_along_axis(S, part, axis=1)
    return np.take_along_axis(part, np.argsort(-sub, axis=1), axis=1)


def _micro_f1(tp: int, n_pred: int, n_true: int) -> float:
    return 2 * tp / (n_pred + n_true) if (n_pred + n_true) else 0.0


def tune_threshold(S: np.ndarray, Y: sp.csr_matrix, grid: Optional[Sequence[float]] = None) -> Dict:
    """Global threshold maximising micro-F1 on (S, Y). Uses a quantile grid of S."""
    Yd = Y.toarray().astype(bool)
    if grid is None:
        flat = S.ravel()
        # candidate thresholds concentrated in the upper tail where decisions happen
        qs = np.unique(np.concatenate([np.linspace(0.9, 0.99999, 120)]))
        grid = np.unique(np.quantile(flat, qs))
    n_true = int(Yd.sum())
    best = {"threshold": None, "micro_f1": -1.0}
    for t in grid:
        P = S >= t
        tp = int((P & Yd).sum())
        f = _micro_f1(tp, int(P.sum()), n_true)
        if f > best["micro_f1"]:
            best = {"threshold": float(t), "micro_f1": f}
    return best


def tune_topk(S: np.ndarray, Y: sp.csr_matrix, k_max: int = 30) -> Dict:
    """Best fixed number of tags per article by micro-F1."""
    Yd = Y.toarray().astype(bool)
    k_max = min(k_max, S.shape[1])
    order = _topk_order(S, k_max)
    hits = np.take_along_axis(Yd, order, axis=1).cumsum(axis=1)
    n_true = int(Yd.sum())
    n = S.shape[0]
    f = [_micro_f1(int(hits[:, k - 1].sum()), n * k, n_true) for k in range(1, k_max + 1)]
    k_best = int(np.argmax(f)) + 1
    return {"k": k_best, "micro_f1": float(f[k_best - 1]), "curve": f}


def precision_recall_at_k(S: np.ndarray, Y: sp.csr_matrix, ks=(1, 5, 10, 20)) -> Dict[str, float]:
    Yd = Y.toarray().astype(bool)
    kmax = min(max(ks), S.shape[1])
    order = _topk_order(S, kmax)
    hits = np.take_along_axis(Yd, order, axis=1).cumsum(axis=1)
    n_rel = np.maximum(Yd.sum(axis=1), 1)
    out = {}
    for k in ks:
        k2 = min(k, kmax)
        out[f"P@{k}"] = float((hits[:, k2 - 1] / k2).mean())
        out[f"R@{k}"] = float((hits[:, k2 - 1] / n_rel).mean())
    return out


# ---------------------------------------------------------------- metrics
def multilabel_metrics(Y: sp.csr_matrix, P: sp.csr_matrix, full_gold_counts: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Standard multi-label metrics on the label vocabulary.

    * macro-F1 is averaged over labels that occur in ``Y`` (labels with no
      positives in the evaluation split are excluded instead of counted as 0).
    * ``recall_vs_all_gold`` divides true positives by *all* gold tags,
      including tags outside the vocabulary, i.e. what a user would see.
    """
    Y = Y.tocsr().astype(np.int8)
    P = P.tocsr().astype(np.int8)
    support = np.asarray(Y.sum(axis=0)).ravel()
    present = support > 0
    tp = np.asarray(Y.multiply(P).sum(axis=0)).ravel()
    pp = np.asarray(P.sum(axis=0)).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        prec_l = np.where(pp > 0, tp / pp, 0.0)
        rec_l = np.where(support > 0, tp / support, 0.0)
        f1_l = np.where(prec_l + rec_l > 0, 2 * prec_l * rec_l / (prec_l + rec_l), 0.0)
    TP, PP, TT = tp.sum(), pp.sum(), support.sum()
    out = {
        "micro_precision": float(TP / PP) if PP else 0.0,
        "micro_recall": float(TP / TT) if TT else 0.0,
        "micro_f1": float(2 * TP / (PP + TT)) if (PP + TT) else 0.0,
        "macro_f1": float(f1_l[present].mean()) if present.any() else 0.0,
        "weighted_f1": float((f1_l * support).sum() / support.sum()) if support.sum() else 0.0,
        "samples_f1": float(skm.f1_score(Y, P, average="samples", zero_division=0)),
        "jaccard_samples": float(skm.jaccard_score(Y, P, average="samples", zero_division=0)),
        "hamming_loss": float(skm.hamming_loss(Y.toarray(), P.toarray())),
        "subset_accuracy": float((abs(Y - P).sum(axis=1) == 0).mean()),
        "avg_pred_tags": float(PP / Y.shape[0]),
        "labels_ever_predicted": float((pp > 0).mean()),
    }
    if full_gold_counts is not None:
        out["recall_vs_all_gold"] = float(TP / full_gold_counts.sum())
    return out


def per_label_report(Y: sp.csr_matrix, P: sp.csr_matrix, vocab: Sequence[str], train_freq: np.ndarray) -> pd.DataFrame:
    Y = Y.tocsr().astype(np.int8)
    P = P.tocsr().astype(np.int8)
    support = np.asarray(Y.sum(axis=0)).ravel()
    tp = np.asarray(Y.multiply(P).sum(axis=0)).ravel()
    pp = np.asarray(P.sum(axis=0)).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(pp > 0, tp / pp, 0.0)
        rec = np.where(support > 0, tp / support, 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    return pd.DataFrame({
        "tag": list(vocab), "train_freq": train_freq, "test_support": support, "predicted": pp,
        "tp": tp, "fp": pp - tp, "fn": support - tp, "precision": prec, "recall": rec, "f1": f1,
    })


def per_doc_f1(Y: sp.csr_matrix, P: sp.csr_matrix) -> np.ndarray:
    Y = Y.tocsr().astype(np.int8)
    P = P.tocsr().astype(np.int8)
    tp = np.asarray(Y.multiply(P).sum(axis=1)).ravel()
    denom = np.asarray(Y.sum(axis=1)).ravel() + np.asarray(P.sum(axis=1)).ravel()
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)


def binary_confusions(Y: sp.csr_matrix, P: sp.csr_matrix, cols: Sequence[int]) -> np.ndarray:
    """Per-label 2x2 confusion matrices [[TN, FP], [FN, TP]] for selected columns."""
    Yd = Y[:, cols].toarray().astype(bool)
    Pd = P[:, cols].toarray().astype(bool)
    out = np.zeros((len(cols), 2, 2), dtype=np.int64)
    out[:, 0, 0] = (~Yd & ~Pd).sum(axis=0)
    out[:, 0, 1] = (~Yd & Pd).sum(axis=0)
    out[:, 1, 0] = (Yd & ~Pd).sum(axis=0)
    out[:, 1, 1] = (Yd & Pd).sum(axis=0)
    return out


def _doc_counts(Y: sp.csr_matrix, P: sp.csr_matrix):
    Y = sp.csr_matrix(Y, dtype=np.int8); P = sp.csr_matrix(P, dtype=np.int8)
    tp = np.asarray(Y.multiply(P).sum(axis=1)).ravel().astype(np.float64)
    return tp, np.asarray(P.sum(axis=1)).ravel().astype(np.float64), np.asarray(Y.sum(axis=1)).ravel().astype(np.float64)


def bootstrap_micro_f1(Y: sp.csr_matrix, preds: Dict[str, sp.csr_matrix], n_boot: int = 300,
                       seed: int = 42, reference: Optional[str] = None) -> pd.DataFrame:
    """Article-level bootstrap of micro-F1 for several prediction matrices.

    All models share the same resampled article sets, so the interval of the
    difference to ``reference`` is a paired comparison.
    """
    rng = np.random.default_rng(seed)
    n = Y.shape[0]
    idx = rng.integers(0, n, size=(n_boot, n))
    counts = {k: _doc_counts(Y, P) for k, P in preds.items()}

    def f1(tp, npred, ngold):
        denom = npred + ngold
        return np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)

    boots = {}
    for k, (tp, npred, ngold) in counts.items():
        boots[k] = f1(tp[idx].sum(1), npred[idx].sum(1), ngold[idx].sum(1))
    rows = []
    for k, (tp, npred, ngold) in counts.items():
        row = {"model": k, "micro_f1": float(f1(tp.sum(), npred.sum(), ngold.sum())),
               "ci_low": float(np.percentile(boots[k], 2.5)), "ci_high": float(np.percentile(boots[k], 97.5))}
        if reference is not None and reference in boots and k != reference:
            d = boots[k] - boots[reference]
            row.update({f"diff_vs_{reference}_low": float(np.percentile(d, 2.5)),
                        f"diff_vs_{reference}_high": float(np.percentile(d, 97.5))})
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")
