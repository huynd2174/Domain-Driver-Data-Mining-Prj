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
