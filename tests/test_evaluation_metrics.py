import numpy as np
import scipy.sparse as sp
from sklearn import metrics as skm
import pandas.testing as pdt

from vnnews import evaluation as ev


def test_per_doc_f1_hand_example():
    Y = sp.csr_matrix(np.array([[1, 1, 0], [0, 0, 0], [1, 0, 0]], dtype=np.int8))
    P = sp.csr_matrix(np.array([[1, 0, 1], [0, 0, 0], [0, 1, 0]], dtype=np.int8))
    np.testing.assert_allclose(ev.per_doc_f1(Y, P), np.array([0.5, 0.0, 0.0]))


def test_binary_confusions_matches_sklearn():
    rng = np.random.default_rng(0)
    Yd = rng.integers(0, 2, size=(40, 6)).astype(np.int8)
    Pd = rng.integers(0, 2, size=(40, 6)).astype(np.int8)
    Y = sp.csr_matrix(Yd)
    P = sp.csr_matrix(Pd)
    got = ev.binary_confusions(Y, P, cols=[0, 2, 5])
    expected = skm.multilabel_confusion_matrix(Yd, Pd)[[0, 2, 5]]
    np.testing.assert_array_equal(got, expected)


def test_multilabel_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    Yd = rng.integers(0, 2, size=(50, 8)).astype(np.int8)
    Yd[:, 7] = 0
    Pd = rng.integers(0, 2, size=(50, 8)).astype(np.int8)
    Y = sp.csr_matrix(Yd)
    P = sp.csr_matrix(Pd)
    m = ev.multilabel_metrics(Y, P)
    present = np.where(Yd.sum(axis=0) > 0)[0]
    np.testing.assert_allclose(m["micro_precision"], skm.precision_score(Yd, Pd, average="micro", zero_division=0))
    np.testing.assert_allclose(m["micro_recall"], skm.recall_score(Yd, Pd, average="micro", zero_division=0))
    np.testing.assert_allclose(m["micro_f1"], skm.f1_score(Yd, Pd, average="micro", zero_division=0))
    np.testing.assert_allclose(
        m["macro_f1"],
        skm.f1_score(Yd, Pd, average="macro", labels=present, zero_division=0),
    )
    np.testing.assert_allclose(m["hamming_loss"], skm.hamming_loss(Yd, Pd))


def test_tune_topk_agrees_with_brute_force():
    rng = np.random.default_rng(0)
    S = rng.random((30, 10))
    Yd = rng.integers(0, 2, size=(30, 10)).astype(np.int8)
    Yd[np.arange(30), rng.integers(0, 10, size=30)] = 1
    Y = sp.csr_matrix(Yd)
    f1s = []
    for k in range(1, 11):
        Pk = ev.predict_topk(S, k)
        f1s.append(ev.multilabel_metrics(Y, Pk)["micro_f1"])
    best_val = max(f1s)
    best_k = int(np.argmax(f1s)) + 1
    res = ev.tune_topk(S, Y, k_max=10)
    np.testing.assert_allclose(res["micro_f1"], best_val)
    if sum(np.isclose(f, best_val) for f in f1s) == 1:
        assert res["k"] == best_k


def test_tune_threshold_value_is_reproducible():
    rng = np.random.default_rng(0)
    S = rng.random((30, 8))
    Y = sp.csr_matrix(rng.integers(0, 2, size=(30, 8)).astype(np.int8))
    res = ev.tune_threshold(S, Y)
    P = sp.csr_matrix((S >= res["threshold"]).astype(np.int8))
    m = ev.multilabel_metrics(Y, P)
    np.testing.assert_allclose(m["micro_f1"], res["micro_f1"])


def test_predict_threshold_min_one():
    rng = np.random.default_rng(0)
    S = rng.random((20, 5))
    P1 = ev.predict_threshold(S, 2.0, min_one=True).toarray()
    assert np.all(P1.sum(axis=1) == 1)
    assert np.all(P1[np.arange(20), S.argmax(axis=1)] == 1)
    P0 = ev.predict_threshold(S, 2.0, min_one=False).toarray()
    assert np.all(P0 == 0)


def test_per_label_report_counts_consistent():
    rng = np.random.default_rng(0)
    Y = sp.csr_matrix(rng.integers(0, 2, size=(30, 6)).astype(np.int8))
    P = sp.csr_matrix(rng.integers(0, 2, size=(30, 6)).astype(np.int8))
    vocab = ["a", "b", "c", "d", "e", "f"]
    train_freq = np.ones(6, dtype=int)
    df = ev.per_label_report(Y, P, vocab, train_freq)
    np.testing.assert_array_equal((df["tp"] + df["fp"]).to_numpy(), df["predicted"].to_numpy())
    np.testing.assert_array_equal((df["tp"] + df["fn"]).to_numpy(), df["test_support"].to_numpy())


def test_bootstrap_paired_identical_models():
    rng = np.random.default_rng(0)
    Y = sp.csr_matrix(rng.integers(0, 2, size=(40, 6)).astype(np.int8))
    P = sp.csr_matrix(rng.integers(0, 2, size=(40, 6)).astype(np.int8))
    preds = {"m1": P, "m2": P.copy()}
    df1 = ev.bootstrap_micro_f1(Y, preds, n_boot=200, seed=1, reference="m1")
    df2 = ev.bootstrap_micro_f1(Y, preds, n_boot=200, seed=1, reference="m1")
    np.testing.assert_allclose(df1.loc["m2", "diff_vs_m1_low"], 0.0)
    np.testing.assert_allclose(df1.loc["m2", "diff_vs_m1_high"], 0.0)
    pdt.assert_frame_equal(df1, df2)
