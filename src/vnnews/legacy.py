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


def find_vncorenlp_jar() -> Optional[str]:
    """Locate ``VnCoreNLP-1.1.1.jar`` (the version the 2024 notebooks used) with its ``models/`` folder."""
    import os
    from pathlib import Path

    env = os.environ.get("VNCORENLP_JAR")
    if env and Path(env).exists():
        return env
    for root in ("/kaggle/input", "VnCoreNLP", "../VnCoreNLP"):
        rp = Path(root)
        if not rp.exists():
            continue
        for jar in sorted(rp.rglob("VnCoreNLP-1.1.1.jar")):
            if (jar.parent / "models" / "wordsegmenter").exists():
                return str(jar)
    return None


def get_segmenter(prefer: Sequence[str] = ("underthesea", "pyvi")):
    """Return (name, function) of the first available Vietnamese word segmenter.

    ``"vncorenlp"`` is the team's first choice in 2024 (``VnCoreNLP(jar).tokenize``); it needs Java and the
    jar with its models. Each worker process starts its own VnCoreNLP server on a free port.
    """
    for name in prefer:
        try:
            if name == "vncorenlp":
                import shutil
                jar = find_vncorenlp_jar()
                if jar is None or shutil.which("java") is None:
                    continue
                from vncorenlp import VnCoreNLP  # type: ignore
                vc = VnCoreNLP(jar, annotators="wseg", max_heap_size="-Xmx2g")
                return name, lambda s, _vc=vc: " ".join(t for sent in _vc.tokenize(s) for t in sent)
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


_FALLBACK: Optional[Callable[[str], str]] = None


def _init(seg_prefer, stopwords):
    global _SEGMENTER, _SEGMENTER_NAME, _STOPWORDS, _FALLBACK
    _SEGMENTER_NAME, _SEGMENTER = get_segmenter(seg_prefer)
    rest = [p for p in seg_prefer if p != _SEGMENTER_NAME]
    _FALLBACK = get_segmenter(rest)[1] if rest else None
    _STOPWORDS = stopwords


def preprocess_content(content: str) -> str:
    """Original content preprocessing (regex -> segmentation -> stopwords -> lower)."""
    text = ORIGINAL_KEEP_RE.sub(" ", content if isinstance(content, str) else "")
    try:                       # 2024 code: VnCoreNLP first, underthesea if it raises, raw text last
        tokens = _SEGMENTER(text).split()
    except Exception:
        try:
            tokens = _FALLBACK(text).split() if _FALLBACK else text.split()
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


# --------------------------------------------------------------------------------------------
# dataset_analysis.ipynb: coverage curve and the "knowledge mining" experiment
# --------------------------------------------------------------------------------------------

def coverage_curve(tag_bow, step: int = 100):
    """Original ``content_covered_fn`` loop: % of articles with >= 1 of the top-n tags, n = step, 2*step, ..."""
    import numpy as np

    freq = np.asarray(tag_bow.sum(axis=0)).ravel()
    order = np.argsort(-freq, kind="stable")
    csc = tag_bow.tocsc()
    covered = np.zeros(tag_bow.shape[0], dtype=bool)
    ns, pct = [], []
    prev = 0
    for n in range(step, tag_bow.shape[1], step):
        cols = order[prev:n]
        covered |= np.asarray(csc[:, cols].sum(axis=1)).ravel() > 0
        prev = n
        ns.append(n)
        pct.append(round(covered.mean() * 100, 3))
    return ns, pct


def stratified_cluster_sample(df, cluster_col: str, frac: float, seed: int = 42):
    """Original sampling: n per cluster proportional to cluster size, ``sample(random_state=42)``."""
    import pandas as pd

    dist = df[cluster_col].value_counts()
    total = int(frac * len(df))
    per = (dist / dist.sum() * total).round().astype(int)
    parts = [df[df[cluster_col] == cid].sample(n=n, random_state=seed) for cid, n in per.items()]
    return pd.concat(parts).reset_index(drop=True)


NER_KEEP_RE = re.compile(
    r"[^a-zA-Záàảãạâấầẩẫậăắằẳẵặđéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵ"
    r"ÁÀẢÃẠÂẤẦẨẪẬĂẮẰẲẴẶĐÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴ\s]+"
)


def extract_person_names_original(text: str) -> str:
    """``extract_named_entities`` as written in 2024: B-PER words only, joined with commas."""
    from underthesea import ner  # type: ignore

    text = ORIGINAL_KEEP_RE.sub(" ", text)
    clean = NER_KEEP_RE.sub(" ", text)
    return ",".join(w for w, _pos, _chunk, tag in ner(clean) if tag in ["B-PER"])


def name_in_tags_original(people_name: str, tags_list) -> bool:
    """``check_nouns_in_tags`` as written in 2024.

    ``people_name`` is the comma-joined *string*, so ``any(noun in tags_list for noun in people_name)``
    iterates over its characters. A single character is never a whole tag, which is why the 2024
    experiment always returned 0 %.
    """
    return any(noun in tags_list for noun in people_name)


def extract_person_names_fixed(text: str) -> List[str]:
    """Person names as full B-PER + I-PER spans (the merging logic of the 2024 notebook's last cell)."""
    from underthesea import ner  # type: ignore

    clean = NER_KEEP_RE.sub(" ", ORIGINAL_KEEP_RE.sub(" ", text))
    names, cur = [], []
    for w, _pos, _chunk, tag in ner(clean):
        if tag == "B-PER":
            if cur:
                names.append(" ".join(cur))
            cur = [w]
        elif tag == "I-PER" and cur:
            cur.append(w)
        else:
            if cur:
                names.append(" ".join(cur))
            cur = []
    if cur:
        names.append(" ".join(cur))
    return list(dict.fromkeys(n.strip() for n in names if n.strip()))


def name_in_tags_fixed(names: Sequence[str], tags_list: Sequence[str]) -> bool:
    """Case-insensitive whole-tag match of any extracted person name."""
    tl = {t.strip().lower() for t in tags_list}
    return any(n.lower() in tl for n in names)


# --------------------------------------------------------------------------------------------
# sol_with_cnn_ver1/2.ipynb: Keras ``Tokenizer`` and ``pad_sequences`` (removed in Keras 3)
# --------------------------------------------------------------------------------------------

KERAS_FILTERS = '!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n'


class KerasLikeTokenizer:
    """Port of ``keras.preprocessing.text.Tokenizer(lower=True)`` with default settings.

    Note the default filters remove ``_``, so the segmented word ``giá_vàng`` becomes two tokens,
    exactly as in the 2024 CNN notebooks.
    """

    def __init__(self, lower: bool = True, filters: str = KERAS_FILTERS):
        self.lower = lower
        self._table = str.maketrans({c: " " for c in filters})
        self.word_index = {}

    def _split(self, text: str) -> List[str]:
        if self.lower:
            text = text.lower()
        return text.translate(self._table).split()

    def fit_on_texts(self, texts: Iterable[str]) -> "KerasLikeTokenizer":
        from collections import Counter

        counts: Counter = Counter()
        for t in texts:
            counts.update(self._split(t))
        # Keras sorts by count (descending); ties keep first-seen order (Counter preserves insertion order)
        ordered = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        self.word_index = {w: i + 1 for i, (w, _) in enumerate(ordered)}
        return self

    def texts_to_sequences(self, texts: Iterable[str]) -> List[List[int]]:
        wi = self.word_index
        return [[wi[w] for w in self._split(t) if w in wi] for t in texts]


def pad_sequences(seqs: Sequence[Sequence[int]], maxlen: int, padding: str = "post", truncating: str = "pre"):
    """Port of ``keras.utils.pad_sequences`` (int32, value 0)."""
    import numpy as np

    out = np.zeros((len(seqs), maxlen), dtype=np.int32)
    for i, s in enumerate(seqs):
        if not len(s):
            continue
        s = s[-maxlen:] if truncating == "pre" else s[:maxlen]
        if padding == "post":
            out[i, : len(s)] = s
        else:
            out[i, -len(s):] = s
    return out
