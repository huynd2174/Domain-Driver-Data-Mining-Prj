# Vietnamese News Analytics and Multi-label Text Classification

Predicting the editor keyword tags of Vietnamese news articles (extreme multi-label classification over
6,704 tags), rebuilt on top of a 2024 university team project with a leakage-free evaluation protocol,
a data audit, extended EDA, stronger models and error analysis.

[![CI](https://github.com/huynd2174/Domain-Driver-Data-Mining-Prj/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)

> **Status.** Original course project: December 2024 (team of three). Upgrade: December 2026 (this branch).
> Every number below comes from a full run of `notebooks/00_complete_analysis.ipynb` on Kaggle (CPU,
> private notebook). The GPU notebook (TextCNN, PhoBERT) has **not** been executed yet and reports no
> results.

## Table of contents

1. [Problem](#1-problem)
2. [Business context](#2-business-context)
3. [What the original project did and what changed](#3-what-the-original-project-did-and-what-changed)
4. [Dataset](#4-dataset)
5. [Architecture](#5-architecture)
6. [Data audit](#6-data-audit)
7. [Exploratory analysis](#7-exploratory-analysis)
8. [Preprocessing](#8-preprocessing)
9. [Models](#9-models)
10. [Evaluation protocol](#10-evaluation-protocol)
11. [Results](#11-results)
12. [Error analysis](#12-error-analysis)
13. [Key findings](#13-key-findings)
14. [Recommendations](#14-recommendations)
15. [Limitations](#15-limitations)
16. [Future work](#16-future-work)
17. [How to run](#17-how-to-run)
18. [Repository structure](#18-repository-structure)
19. [Testing and CI](#19-testing-and-ci)
20. [Team, credits and licence](#20-team-credits-and-licence)

## 1. Problem

Vietnamese online newspapers attach about twenty free-text keyword tags to every article ("giá vàng",
"liên bang nga", "điểm chuẩn"). Given the article text, predict its tags. With 160,939 distinct raw tags
and a power-law frequency distribution, this is an *extreme multi-label* problem: the model must rank
thousands of candidate tags per article and decide how many to keep.

## 2. Business context

Tag suggestions help editors tag consistently and faster, and tags drive related-article links, topic
pages and search. The useful output is a short ranked list that an editor accepts or rejects, so the
project reports precision (how many suggestions are right), recall (how many of the editor's tags are
recovered) and results per tag frequency, not only one aggregate score.

## 3. What the original project did and what changed

The 2024 notebooks are kept unchanged in `model/` (HTML copies in `notebook_html_view/`). The new
notebook re-runs them first (Part A) and then fixes and extends them.

| Original (2024) | Kept / re-run | Fixed | Added |
|---|---|---|---|
| `train_data_preprocessed.ipynb`: drop exact duplicates and single-sentence articles, character regex, VnCoreNLP segmentation (underthesea fallback), custom stopwords, tag normalisation | Ported verbatim to `src/vnnews/legacy.py`, re-run on the full data | Duplicates differing only in case, punctuation or tags are merged (tag union) **before** splitting | Text normalisation (NFC, tone placement), quality report |
| `dataset_analysis.ipynb`: tag frequencies, 6,704 tags used at least 60 times (99.847 % article coverage), K-Means | Re-computed; same label-space size | Vocabulary built from the training split only | Long tail, co-occurrence, tag extractiveness, n-grams, interpreted clusters |
| `sol_with_ml.ipynb`: TF-IDF (100k), One-vs-Rest SGDClassifier and LogisticRegression, `predict()`, single 90/10 split | Reproduced with the original protocol (Part A) | 80/10/10 split; decision threshold / top-k tuned on validation; test scored once | Popularity baseline, Multinomial NB, Linear SVM, kNN tag voting, lexical matcher, hybrid blend; memory-light streaming One-vs-Rest |
| `sol_with_cnn_ver1/2.ipynb`: Keras TextCNN, threshold tuned **on the test set** (reported micro-F1 0.448, optimistic) | Same architecture in `notebooks/01_gpu_deep_learning.ipynb` | Threshold tuned on validation | Optional PhoBERT fine-tuning (not yet run) |
| `solution_compare.ipynb`: micro / macro / samples F1 | Same metrics kept | Like-for-like comparison on one split | Weighted F1, Jaccard, Hamming loss, P@k, recall against all gold tags, per-label and per-frequency reports, confusion matrices, error analysis |
| Hard-coded local paths, macOS-pinned `requirements.txt` | Old list kept as `requirements-legacy.txt` | Dataset auto-detection (Kaggle or local), minimal requirements | One Run-All notebook, package, tests, CI |

Full list: [CHANGELOG.md](CHANGELOG.md). Audit and scoring: [docs/audit_report.md](docs/audit_report.md).

## 4. Dataset

| File | Rows | Columns | Notes |
|---|---|---|---|
| `articles_training.tsv` | 99,850 | `content`, `tags` (comma-separated) | Course dataset, public on Kaggle as [`phngkhinguyn/dddm-dataset-public`](https://www.kaggle.com/datasets/phngkhinguyn/dddm-dataset-public) (ODbL, uploaded by team member Phùng Khôi Nguyên) |

The data is not stored in this repository. Column meanings and derived fields:
[docs/data_dictionary.md](docs/data_dictionary.md).

## 5. Architecture

```mermaid
flowchart LR
    A[articles_training.tsv] --> B[Part A: original preprocessing<br/>regex, segmentation, stopwords]
    B --> C[Original protocol re-run<br/>TF-IDF 100k + OvR SGD / LR]
    B --> D[Part B: audit<br/>normalised duplicates merged]
    D --> E[80/10/10 split, seed 42]
    E --> F[train-only 6,704-tag vocabulary<br/>train-only TF-IDF]
    F --> G[Popularity, SGD, LR, NB, Linear SVM,<br/>kNN voting, lexical, hybrid]
    G --> H[threshold or top-k tuned on validation]
    H --> I[test scored once]
    I --> J[metrics, per-label, per-frequency,<br/>error analysis]
```

Details: [docs/methodology.md](docs/methodology.md).

## 6. Data audit

__AUDIT__

## 7. Exploratory analysis

__EDA__

## 8. Preprocessing

The original preprocessing is the base and is applied unchanged (`src/vnnews/legacy.py`):

1. Drop exact duplicates and articles with a single sentence (`underthesea.sent_tokenize`).
2. Keep Vietnamese letters, digits and spaces with the team's original regex; lowercase.
3. Word segmentation: VnCoreNLP in 2024; here its underthesea fallback (VnCoreNLP needs a Java server).
4. Remove the team's custom stopword list (`vietnamese-stopwords/vietnamese-stopwords-dash-custom.txt`).
5. Tags: lowercase, strip, spaces to `_` so they match segmented words.

Added on top: Unicode NFC and tone-placement canonicalisation for fingerprinting, merging of duplicate
groups with the union of their tags, and removal of stubs under 20 words.

## 9. Models

| Model | Idea | Origin |
|---|---|---|
| Popularity | Rank tags by training frequency (dummy baseline) | new |
| SGDClassifier (OvR) | Linear SVM-style loss, one classifier per tag | original |
| Logistic Regression (OvR) | Probabilistic linear model per tag | original |
| Multinomial Naive Bayes (OvR) | Word-count likelihoods | new |
| Linear SVM (OvR) | Hinge loss, C = 0.5 | new |
| kNN tag voting | Tags of the 30 most similar training articles, weighted by similarity² | new |
| Lexical matcher | Tags that appear as phrases in the text, scored by P(tag assigned \| phrase occurs) on train | new |
| Hybrid | Blend of kNN, lexical and LR scores, weights chosen on validation | new |
| TextCNN / PhoBERT | GPU notebook, not executed yet | original architecture / new |

One-vs-Rest over 6,704 labels is trained in streamed chunks that keep only the score columns
(`OvRLinear.fit_score`), so the full benchmark fits in Kaggle's CPU memory.

## 10. Evaluation protocol

* De-duplicated articles, random 80/10/10 split (seed 42).
* Label vocabulary and TF-IDF fitted on the training split only.
* For each model a global threshold and a fixed top-k are tuned on validation micro-F1; the better rule
  is applied once to test. The 2024 decision rules (`predict()`) are also reported.
* Metrics: micro, macro, weighted and samples F1; precision and recall; Jaccard; Hamming loss; P@k;
  recall against *all* gold tags (including tags outside the vocabulary).

## 11. Results

__RESULTS__

Figures are in [`reports/figures/`](reports/figures) and metric tables in
[`reports/metrics/`](reports/metrics).

## 12. Error analysis

__ERRORS__

## 13. Key findings

__FINDINGS__

## 14. Recommendations

__RECOMMENDATIONS__

## 15. Limitations

* Tags are free-text editor keywords, not a curated taxonomy; near-synonyms count as different labels.
* Only the 6,704 most frequent tags are modelled, so recall against all gold tags has a ceiling.
* One random split without confidence intervals; differences of a few thousandths are not meaningful.
* VnCoreNLP was replaced by its underthesea fallback, so preprocessed text is close to, not identical
  with, the 2024 CSVs.
* The course test file is unlabelled; results are not comparable to the 2024 class leaderboard.
* No publication dates, so no time-based split.

## 16. Future work

* Run the GPU notebook (TextCNN with the 2024 architecture, PhoBERT) under the fixed protocol.
* Canonicalise tags (synonyms, abbreviations) before training.
* Keyphrase extraction for tags outside the vocabulary; per-label thresholds for frequent tags.

## 17. How to run

**Kaggle (recommended).** Create a notebook from `notebooks/00_complete_analysis.ipynb`, add the dataset
`phngkhinguyn/dddm-dataset-public`, turn Internet on (to install underthesea), then *Save Version →
Save & Run All*. The notebook finds the data under `/kaggle/input` and writes to
`/kaggle/working/outputs`. A full CPU run takes a few hours; set `VNNEWS_FAST=1` for a quick sample run.
Step-by-step guide: [docs/kaggle_guide.md](docs/kaggle_guide.md).

**Locally.**

```bash
git clone https://github.com/huynd2174/Domain-Driver-Data-Mining-Prj.git
cd Domain-Driver-Data-Mining-Prj
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt underthesea
# put articles_training.tsv in data/raw/ (or set VNNEWS_DATA_DIR)
jupyter nbconvert --to notebook --execute notebooks/00_complete_analysis.ipynb
```

**Quick check on synthetic data** (tests the code path only; the numbers mean nothing):

```bash
python scripts/make_synthetic_data.py /tmp/synth 600
VNNEWS_DATA_DIR=/tmp/synth VNNEWS_FAST=1 jupyter nbconvert --to notebook --execute notebooks/00_complete_analysis.ipynb
```

Edit `notebooks/_source/*.py` and rebuild the notebooks with `python scripts/build_notebook.py`.

## 18. Repository structure

```
├── model/                      # original 2024 notebooks (unchanged)
├── notebook_html_view/         # original HTML exports (unchanged)
├── notebooks/
│   ├── 00_complete_analysis.ipynb   # CPU, Run All: Parts A–E
│   ├── 01_gpu_deep_learning.ipynb   # GPU: TextCNN + optional PhoBERT (not yet run)
│   └── _source/                     # percent-format sources of both notebooks
├── src/vnnews/                 # data loading, text, labels, dataset, legacy port, models, evaluation, viz
├── scripts/                    # notebook builder, synthetic data generator
├── tests/                      # pytest suite on synthetic data
├── reports/figures, reports/metrics   # outputs of the Kaggle run
├── docs/                       # methodology, data dictionary, Kaggle guide, audit, interview guide (VI)
├── vietnamese-stopwords/       # the team's stopword lists
└── requirements*.txt
```

## 19. Testing and CI

`pytest` covers text normalisation, tag parsing, duplicate merging, splitting, the models and the
metrics on a synthetic corpus. GitHub Actions runs the tests and executes the notebook end to end on
synthetic data in fast mode on every push.

## 20. Team, credits and licence

* **Original project (Dec 2024):** Phùng Khôi Nguyên, Nguyễn Đức Mạnh, Nguyễn Đức Huy; supervisor
  TS. Trần Mai Vũ. Course *Domain-Driven Data Mining*, Information Systems, VNU University of
  Engineering and Technology (UET – VNU).
* **Upgrade (Dec 2026):** Nguyễn Đức Huy (protocol fixes, audit, EDA, new models, evaluation, packaging,
  documentation), building on the team's original code.
* Dataset: ODbL, as published on Kaggle by Phùng Khôi Nguyên.
* Vietnamese interview notes: [docs/interview_guide_vi.md](docs/interview_guide_vi.md).
