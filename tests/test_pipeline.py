import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from vnnews.dataset import prepare, split
from vnnews.evaluation import (multilabel_metrics, precision_recall_at_k, predict_threshold, predict_topk,
                               tune_threshold, tune_topk)
from vnnews.labels import binarize, build_vocab
from vnnews.models import KNNTagger, LexicalTagger, OvRLinear, PopularityRanker, blend


def test_prepare_merges_duplicates_and_drops_stubs(corpus):
    clean, rep = prepare(corpus, min_words=15)
    assert rep.rows_raw == len(corpus)
    assert rep.duplicate_content_groups == 2
    assert rep.conflicting_tag_groups == 1
    assert rep.short_docs_dropped == 1
    assert clean["text"].is_unique
    merged = clean.loc[clean["content"] == corpus.loc[0, "content"], "tag_list"].iloc[0]
    assert "tag khác" in merged  # union of conflicting tag lists


def test_split_is_disjoint_and_deterministic(corpus):
    clean, _ = prepare(corpus, min_words=15)
    s1, s2 = split(clean, seed=1), split(clean, seed=1)
    assert (s1 == s2).all()
    assert set(s1.unique()) == {"train", "val", "test"}
    assert abs((s1 == "test").mean() - 0.1) < 0.02


def _fit_all(corpus):
    clean, _ = prepare(corpus, min_words=15)
    sp_ = split(clean, seed=0)
    tr, te = clean[sp_ == "train"], clean[sp_ != "train"]
    vocab = build_vocab(tr["tag_list"], top_k=50, min_freq=2)
    Ytr, Yte = binarize(list(tr["tag_list"]), vocab), binarize(list(te["tag_list"]), vocab)
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(tr["text"])  # train only
    Xtr, Xte = vec.transform(tr["text"]), vec.transform(te["text"])
    return tr, te, vocab, Ytr, Yte, Xtr, Xte


def test_models_produce_aligned_scores(corpus):
    tr, te, vocab, Ytr, Yte, Xtr, Xte = _fit_all(corpus)
    scores = {
        "pop": PopularityRanker().fit(Xtr, Ytr).score(Xte),
        "svm": OvRLinear(LinearSVC(), "svm", n_jobs=1).fit(Xtr, Ytr).score(Xte),
        "knn": KNNTagger(k=5).fit(Xtr, Ytr).score(Xte),
        "lex": LexicalTagger(vocab).fit(list(tr["text"]), Ytr).score(list(te["text"])),
    }
    for s in scores.values():
        assert s.shape == Yte.shape and s.dtype == np.float32
    assert np.allclose(scores["knn"].max(), scores["knn"].max().clip(0, 1))
    # on this easy synthetic data, the learned models must beat the dummy baseline
    k = tune_topk(scores["pop"], Yte)["micro_f1"]
    assert tune_topk(scores["knn"], Yte)["micro_f1"] > k
    assert tune_topk(scores["lex"], Yte)["micro_f1"] > k
    assert blend([scores["knn"], scores["lex"]], [0.5, 0.5]).shape == Yte.shape


def test_decision_rules_and_metrics():
    S = np.array([[0.9, 0.2, 0.1], [0.1, 0.8, 0.7], [0.05, 0.04, 0.03]], dtype=np.float32)
    Y = sp.csr_matrix(np.array([[1, 0, 0], [0, 1, 1], [0, 0, 1]], dtype=np.int8))
    P = predict_threshold(S, 0.5)
    assert P.toarray().tolist() == [[1, 0, 0], [0, 1, 1], [1, 0, 0]]  # min_one fills row 3
    assert predict_topk(S, 1).toarray().sum(axis=1).tolist() == [1, 1, 1]
    m = multilabel_metrics(Y, P)
    assert np.isclose(m["micro_precision"], 3 / 4) and np.isclose(m["micro_recall"], 3 / 4)
    assert np.isclose(m["micro_f1"], 0.75)
    best = tune_threshold(S, Y, grid=[0.02, 0.5, 0.95])
    assert best["threshold"] in (0.02, 0.5)
    assert precision_recall_at_k(S, Y, ks=(1,))["P@1"] == 2 / 3


def test_bootstrap_micro_f1_matches_point_estimate():
    import numpy as np
    import scipy.sparse as sp
    from sklearn.metrics import f1_score
    from vnnews import evaluation as ev

    rng = np.random.default_rng(0)
    Y = sp.csr_matrix(rng.random((200, 30)) < 0.1)
    P = sp.csr_matrix(rng.random((200, 30)) < 0.1)
    out = ev.bootstrap_micro_f1(Y, {"a": P, "b": Y}, n_boot=100, reference="b")
    assert abs(out.loc["a", "micro_f1"] - f1_score(Y, P, average="micro")) < 1e-9
    assert out.loc["a", "ci_low"] <= out.loc["a", "micro_f1"] <= out.loc["a", "ci_high"]
    assert out.loc["b", "micro_f1"] == 1.0 and out.loc["a", "diff_vs_b_high"] < 0


def test_sigmoid_calibrator_is_monotone_and_bounded():
    import numpy as np
    import scipy.sparse as sp
    from vnnews import models as M

    rng = np.random.default_rng(0)
    Y = rng.random((300, 20)) < 0.1
    S = np.where(Y, 1.0, -1.0) + rng.normal(0, 0.8, Y.shape)
    cal = M.SigmoidCalibrator(n_neg=1000).fit(S.astype(np.float32), sp.csr_matrix(Y))
    P = cal.transform(S)
    assert P.min() >= 0 and P.max() <= 1 and cal.a_ > 0
    assert abs(P.mean() - Y.mean()) < 0.05
