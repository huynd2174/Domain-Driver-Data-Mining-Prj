# Changelog

## 2026-12 – Upgrade (branch `upgrade/vietnamese-nlp`)

Built on the original 2024 notebooks, which are kept unchanged in `model/`.

### Results of Kaggle CPU Version 4 and GPU Version 1 (18 Dec 2026)
- CPU Version 4 used VnCoreNLP like 2024 (9.2 min segmentation): hybrid 0.599 [0.596, 0.602], Linear SVM
  0.588; original re-run SGD 0.220 / LR 0.338 (2024: 0.214 / 0.334); knowledge-mining check fixed (0 % -> 67 %).
- GPU: CNN ver1 re-run 0.448 (2024: 0.448), ver2 0.413 (2024: 0.423); same TextCNN under the fixed
  protocol 0.421 [0.416, 0.424].

### Results of Kaggle Version 3 (17 Dec 2026)
- Hybrid (kNN + lexical + Platt-calibrated Linear SVM) micro-F1 0.599 [0.596, 0.602] vs Linear SVM 0.588
  [0.585, 0.591] (paired bootstrap, 300 resamples).
- Equal-budget ablation: sublinear TF-IDF +0.012; syllable bigrams a further +0.005 at 3x training time.

### Kept from the original and re-run
- Preprocessing of `train_data_preprocessed.ipynb`: exact-duplicate and single-sentence filtering, the
  original character regex, word segmentation (VnCoreNLP, the team's first choice, via the private Kaggle dataset `dataset-vncorenlp`; underthesea fallback), the custom
  stopword list, tag normalisation (`src/vnnews/legacy.py`).
- Tag analysis of `dataset_analysis.ipynb` and its 6,704-tag label space.
- Modelling protocol of `sol_with_ml.ipynb` (TF-IDF 100k features, One-vs-Rest SGDClassifier and
  LogisticRegression, original metrics), reproduced as Part A of the notebook.
- K-Means (k = 6) topic clustering, now on TF-IDF with cluster descriptions.
- CNN architecture of `sol_with_cnn_ver1.ipynb` (Keras) in `notebooks/01_gpu_deep_learning.ipynb`.

- Full re-run of every original notebook step (Dec 17): tag-frequency charts, word cloud and coverage curve
  (`dataset_analysis.ipynb`); the "knowledge mining" person-name experiment, re-run as written and fixed
  (the 2024 check iterated over characters, hence its 0 %); unlabelled test-set preprocessing and the
  `clf_sgdc_result.tsv` / `clf_lr_result.tsv` / `cnn_result.tsv` prediction files; the `solution_compare.ipynb`
  chart; CNN ver1 and ver2 re-run exactly on a Kaggle GPU (`01_gpu_deep_learning.ipynb`, Parts A–C), then the
  same CNN under the fixed protocol (Part D). Keras 3 dropped `Tokenizer`/`pad_sequences`, so exact ports live
  in `vnnews.legacy`.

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
