# Changelog

## 2026-12 – Upgrade (branch `upgrade/vietnamese-nlp`)

Built on the original 2024 notebooks, which are kept unchanged in `model/`.

### Kept from the original and re-run
- Preprocessing of `train_data_preprocessed.ipynb`: exact-duplicate and single-sentence filtering, the
  original character regex, word segmentation (underthesea, the team's VnCoreNLP fallback), the custom
  stopword list, tag normalisation (`src/vnnews/legacy.py`).
- Tag analysis of `dataset_analysis.ipynb` and its 6,704-tag label space.
- Modelling protocol of `sol_with_ml.ipynb` (TF-IDF 100k features, One-vs-Rest SGDClassifier and
  LogisticRegression, original metrics), reproduced as Part A of the notebook.
- K-Means (k = 6) topic clustering, now on TF-IDF with cluster descriptions.
- CNN architecture of `sol_with_cnn_ver1.ipynb` (Keras) in `notebooks/01_gpu_deep_learning.ipynb`.

### Fixed
- Duplicates: copies that differ in tags, case or punctuation are merged before splitting (the original
  split could place the same article in train and test).
- Label vocabulary built from the training split only.
- Thresholds / top-k tuned on a validation split; the CNN threshold had been tuned on the test split.
- Like-for-like comparison: every model uses the same split, labels and decision procedure.
- Hard-coded paths and notebook chain replaced by a single Run-All notebook with dataset auto-detection.
- `requirements.txt` replaced by a minimal list (the old pinned macOS list is kept as `requirements-legacy.txt`).

### Added
- `src/vnnews` package, unit tests, GitHub Actions CI, synthetic-data smoke test.
- Data audit, extended EDA (length, long tail, coverage, co-occurrence, tag extractiveness, n-grams).
- Models: popularity baseline, Multinomial NB, Linear SVM, kNN tag voting, lexical matcher, hybrid.
- Evaluation: macro/weighted/samples F1, Jaccard, P@k, recall against all gold tags, per-label and
  per-frequency analysis, confusion matrices, error analysis, near-duplicate leakage check, ablation of
  word segmentation vs syllable n-grams.
- Docs: methodology, data dictionary, Kaggle guide, audit report, Vietnamese interview guide.

## 2024-12 – Original course project
Team: Phung Khoi Nguyen, Nguyen Duc Manh, Nguyen Duc Huy. Notebooks in `model/`, HTML exports in
`notebook_html_view/`.
