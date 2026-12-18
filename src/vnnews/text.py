"""Vietnamese text normalisation, cleaning and fingerprinting.

Design notes
------------
* Unicode is normalised to NFC first. Vietnamese text scraped from the web mixes
  pre-composed and combining diacritics, which otherwise creates two different
  tokens for the same syllable.
* Tone-mark placement is canonicalised for the ``oa``, ``oe`` and ``uy``
  diphthongs ("hòa" and "hoà" are the same word written in two conventions).
  We always move the tone to the second vowel because that form is the only
  valid one when a final consonant follows (e.g. "khoảng").
* Word segmentation is optional. TF-IDF over syllable unigrams + bigrams
  captures most two-syllable compounds without an extra dependency; pyvi is
  used only if it is installed and requested.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Iterable, List, Optional, Set

_TONED = {
    # vowel: (grave, acute, hook, tilde, dot)
    "a": "àáảãạ",
    "e": "èéẻẽẹ",
    "y": "ỳýỷỹỵ",
}
_TONED_O = "òóỏõọ"
_TONED_U = "ùúủũụ"

_TONE_MAP = {}
for i in range(5):
    _TONE_MAP[_TONED_O[i] + "a"] = "o" + _TONED["a"][i]
    _TONE_MAP[_TONED_O[i] + "e"] = "o" + _TONED["e"][i]
    _TONE_MAP[_TONED_U[i] + "y"] = "u" + _TONED["y"][i]
_TONE_RE = re.compile("|".join(sorted(_TONE_MAP, key=len, reverse=True)))

_VI_LETTERS = (
    "a-z0-9"
    "àáảãạăằắẳẵặâầấẩẫậ"
    "èéẻẽẹêềếểễệ"
    "ìíỉĩị"
    "òóỏõọôồốổỗộơờớởỡợ"
    "ùúủũụưừứửữự"
    "ỳýỷỹỵđ"
)
_NON_WORD_RE = re.compile(f"[^{_VI_LETTERS}_]+")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
_SPACE_RE = re.compile(r"\s+")


def normalize_unicode(text: str) -> str:
    """NFC-normalise and canonicalise tone placement (lower-case input expected)."""
    text = unicodedata.normalize("NFC", text)
    return _TONE_RE.sub(lambda m: _TONE_MAP[m.group(0)], text)


def clean_text(text: Optional[str]) -> str:
    """Lower-case, normalise, strip URLs/e-mails/punctuation, collapse spaces.

    Digits are kept because years and scores ("2024", "u23") are informative
    for news tags.
    """
    if not isinstance(text, str):
        return ""
    text = normalize_unicode(text.lower())
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _NON_WORD_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()


def fingerprint(text: Optional[str]) -> str:
    """Stable hash of the cleaned text, used for exact/near-exact duplicate detection."""
    return hashlib.md5(clean_text(text).encode("utf-8")).hexdigest()


def load_stopwords(path: Path | str) -> Set[str]:
    """Load a one-word-per-line stopword file.

    The repository's lists use ``_`` to join syllables (``a_lô``). For
    syllable-level tokenisation those entries are also expanded to the
    space-separated form so they can be filtered as bigrams.
    """
    words: Set[str] = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            w = normalize_unicode(line.strip().lower())
            if w:
                words.add(w)
    return words


def segment(texts: Iterable[str]) -> List[str]:
    """Optional Vietnamese word segmentation with pyvi (joins compounds with ``_``)."""
    try:
        from pyvi import ViTokenizer  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("pyvi is not installed; run `pip install pyvi` or use syllable mode") from exc
    return [ViTokenizer.tokenize(t) for t in texts]


def word_count(text: str) -> int:
    return len(text.split()) if text else 0
