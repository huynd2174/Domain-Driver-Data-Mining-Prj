import unicodedata

import numpy as np

from vnnews.labels import binarize, build_vocab, coverage, parse_tags
from vnnews.text import clean_text, fingerprint, normalize_unicode


def test_nfc_and_tone_placement_are_canonical():
    decomposed = unicodedata.normalize("NFD", "hòa bình")
    assert normalize_unicode(decomposed) == normalize_unicode("hoà bình") == "hoà bình"
    assert normalize_unicode("thủy điện") == "thuỷ điện"
    # tone must stay on 'a' when a final consonant follows
    assert normalize_unicode("khoảng") == "khoảng"


def test_clean_text_keeps_vietnamese_and_digits():
    s = clean_text("Giá VÀNG hôm nay (16/12/2024) tăng mạnh! https://x.vn/a")
    assert s == "giá vàng hôm nay 16 12 2024 tăng mạnh"


def test_fingerprint_ignores_case_and_punctuation():
    assert fingerprint("Bão số 3, gây mưa lớn.") == fingerprint("bão số 3 gây mưa lớn")


def test_parse_tags_normalises_and_deduplicates():
    assert parse_tags("Giá Vàng, giá vàng ,TP.HCM,,") == ["giá vàng", "tp hcm"]
    assert parse_tags(None) == []


def test_vocab_is_frequency_ordered_and_respects_min_freq():
    lists = [["a", "b"], ["a", "c"], ["a", "b"], ["d"]]
    assert build_vocab(lists, top_k=10, min_freq=2) == ["a", "b"]
    assert build_vocab(lists, top_k=1, min_freq=1) == ["a"]


def test_binarize_and_coverage():
    vocab = ["a", "b"]
    Y = binarize([["a", "z"], ["b"], ["z"]], vocab)
    assert Y.toarray().tolist() == [[1, 0], [0, 1], [0, 0]]
    tag_share, doc_share = coverage([["a", "z"], ["b"], ["z"]], vocab)
    assert np.isclose(tag_share, 2 / 4) and np.isclose(doc_share, 2 / 3)


def test_keras_like_tokenizer_and_padding():
    from vnnews import legacy

    tok = legacy.KerasLikeTokenizer().fit_on_texts(["giá_vàng tăng giá", "Giá giảm"])
    assert tok.word_index["giá"] == 1            # most frequent first, '_' split like Keras
    seqs = tok.texts_to_sequences(["giá_vàng xyz"])
    assert seqs == [[1, tok.word_index["vàng"]]]
    P = legacy.pad_sequences(seqs + [[5, 6, 7, 8]], maxlen=3)
    assert P.tolist() == [[1, tok.word_index["vàng"], 0], [6, 7, 8]]


def test_original_name_check_bug_is_reproduced():
    from vnnews import legacy

    tags = ["Elon Musk", "Tesla"]
    assert legacy.name_in_tags_original("Elon Musk", tags) is False   # iterates characters
    assert legacy.name_in_tags_fixed(["elon musk"], tags) is True


def test_coverage_curve_monotone():
    import numpy as np
    import scipy.sparse as sp
    from vnnews import legacy

    rng = np.random.default_rng(0)
    B = sp.csr_matrix(rng.random((50, 450)) < 0.01)
    ns, pct = legacy.coverage_curve(B, step=100)
    assert ns == [100, 200, 300, 400] and all(a <= b for a, b in zip(pct, pct[1:]))
