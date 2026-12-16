"""The 2024 team pipeline, ported from the original notebooks so it can be re-run.

Source notebooks (kept unchanged in ``model/``):

* ``train_data_preprocessed.ipynb`` / ``test_data_preprocessed.ipynb``
  - drop exact duplicate rows, drop articles with a single sentence;
  - keep Vietnamese letters and digits (regex below, copied verbatim);
  - word segmentation with VnCoreNLP, falling back to underthesea;
  - remove stopwords from ``vietnamese-stopwords-dash-custom.txt``; lower-case;
  - tags: spaces -> ``_``, lower-case.
* ``sol_with_ml.ipynb``: 6,704 most frequent tags, ``train_test_split(test_size=0.1,
  random_state=23)``, ``TfidfVectorizer(max_features=100000)`` + ``OneVsRestClassifier`` with
  ``SGDClassifier()`` and ``LogisticRegression()``, evaluated with ``predict()``.

VnCoreNLP needs a Java server, so here underthesea (the team's own fallback) is
the default segmenter; pyvi is used if underthesea is unavailable.
"""

from __future__ import annotations

import re
from multiprocessing import Pool
from typing import Callable, Iterable, List, Optional, Sequence, Set

# copied verbatim from train_data_preprocessed.ipynb (cell 14)
ORIGINAL_KEEP_RE = re.compile(
    r"[^0-9a-zA-Záàảãạâấầẩẫậăắằẳẵặđéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵ"
    r"ÁÀẢÃẠÂẤẦẨẪẬĂẮẰẲẴẶĐÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴ]+"
)

ORIGINAL_TOP_TAGS = 6704       # dataset_analysis.ipynb: tags used >= 60 times, 99.85% article coverage
ORIGINAL_SPLIT_SEED = 23       # sol_with_ml.ipynb
ORIGINAL_TEST_SIZE = 0.1
ORIGINAL_TFIDF_MAX_FEATURES = 100_000

_SEGMENTER: Optional[Callable[[str], str]] = None
_SEGMENTER_NAME = "none"
_STOPWORDS: Set[str] = set()


def load_original_stopwords(path) -> Set[str]:
    """Read the stopword file exactly as the 2024 notebooks did (stripped lines, no normalisation)."""
    with open(path, encoding="utf-8") as fh:
        return {line.strip() for line in fh if line.strip()}


def get_segmenter(prefer: Sequence[str] = ("underthesea", "pyvi")):
    """Return (name, function) of the first available Vietnamese word segmenter."""
    for name in prefer:
        try:
            if name == "underthesea":
                from underthesea import word_tokenize  # type: ignore
                return name, lambda s: word_tokenize(s, format="text")
            if name == "pyvi":
                from pyvi import ViTokenizer  # type: ignore
                return name, ViTokenizer.tokenize
        except Exception:  # pragma: no cover - depends on the environment
            continue
    return "none", lambda s: s


def is_paragraph(content: str) -> bool:
    """Original rule: keep an article only if it has more than one sentence.

    The 2024 code used ``underthesea.sent_tokenize``; a regex sentence splitter
    is used when underthesea is not installed.
    """
    try:
        from underthesea import sent_tokenize  # type: ignore
        return len(sent_tokenize(content)) > 1
    except Exception:
        parts = [p for p in re.split(r"(?<=[.!?…])\s+", content.strip()) if p]
        return len(parts) > 1


def _init(seg_prefer, stopwords):
    global _SEGMENTER, _SEGMENTER_NAME, _STOPWORDS
    _SEGMENTER_NAME, _SEGMENTER = get_segmenter(seg_prefer)
    _STOPWORDS = stopwords


def preprocess_content(content: str) -> str:
    """Original content preprocessing (regex -> segmentation -> stopwords -> lower)."""
    text = ORIGINAL_KEEP_RE.sub(" ", content if isinstance(content, str) else "")
    try:
        tokens = _SEGMENTER(text).split()
    except Exception:
        tokens = text.split()
    tokens = [t for t in tokens if t.lower() not in _STOPWORDS]
    return " ".join(tokens).lower()


def preprocess_tags(tags: str) -> str:
    """Original tag preprocessing: ``"Giá vàng,TP.HCM"`` -> ``"giá_vàng,tp.hcm"``."""
    return ",".join(w.replace(" ", "_") for w in tags.split(",")).lower()


def preprocess_many(contents: Iterable[str], stopwords: Set[str], n_jobs: int = 4,
                    prefer: Sequence[str] = ("underthesea", "pyvi"), chunksize: int = 64) -> List[str]:
    """Run :func:`preprocess_content` in parallel worker processes."""
    contents = list(contents)
    if n_jobs <= 1:
        _init(prefer, stopwords)
        return [preprocess_content(c) for c in contents]
    with Pool(n_jobs, initializer=_init, initargs=(prefer, stopwords)) as pool:
        return pool.map(preprocess_content, contents, chunksize=chunksize)
