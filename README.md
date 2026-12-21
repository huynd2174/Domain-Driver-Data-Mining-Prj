# Vietnamese News Analytics and Multi-label Text Classification

Predicting the editor keyword tags of Vietnamese news articles (extreme multi-label classification over
6,704 tags), rebuilt on top of a 2024 university team project with a leakage-free evaluation protocol,
a data audit, extended EDA, stronger models and error analysis.

[![CI](https://github.com/huynd2174/Domain-Driver-Data-Mining-Prj/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)

> **Status.** Original course project: December 2024 (team of three). Upgrade: December 2026 (this branch).
> Every number below comes from full runs on Kaggle (private notebooks, 18 Dec 2026):
> `notebooks/00_complete_analysis.ipynb` on CPU (all 99,850 articles of the public training file, VnCoreNLP
> segmentation as in 2024, 9.4 hours, Version 4) and `notebooks/01_gpu_deep_learning.ipynb` on a T4 GPU
> (3.6 hours, Version 1). Tables: [`reports/metrics/`](reports/metrics). PhoBERT (off by default) has not
> been run and reports no results.

**Headline.** The 2024 code was re-run and reproduces its reported scores (Logistic Regression micro-F1
0.338 vs 0.334 reported; CNN ver1 0.448 vs 0.448). Under a leakage-controlled protocol with decisions tuned on validation, the
best single model, a One-vs-Rest Linear SVM on the team's original preprocessing, reaches **micro-F1 0.588
and macro-F1 0.519** on 6,704 tags, against 0.324 / 0.174 for the 2024 Logistic Regression setup on the
same split. Blending it with a lexical phrase matcher raises micro-F1 to **0.599** (95% bootstrap CI
0.596–0.602, not overlapping the SVM's). Most of the gain comes from choosing the decision threshold on
validation instead of using `predict()`. The team's TextCNN, re-evaluated under the same protocol, reaches
0.421: the reported 0.448 was helped by tuning its threshold on the test split, and the CNN stays well
behind the linear models.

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

| Check | Result |
|---|---|
| Rows in `articles_training.tsv` | 99,850 |
| Exact duplicate rows / single-sentence articles (original filters) | 728 / 1,180 dropped, 97,942 left |
| Duplicate groups after normalising case, punctuation and Unicode | 127 groups, 257 articles; 76 groups have conflicting tag lists |
| Test articles of the original 90/10 split with an identical copy in its training split | 26 (0.27 %) |
| Stubs under 20 words dropped | 25 |
| Articles in the fixed protocol | 97,787 (train 78,229 / val 9,779 / test 9,779) |
| Most repeated contents | video placeholders such as "Mời quý vị và các bạn đón xem video dưới đây" (115 copies) |

Exact-duplicate leakage in the 2024 split was small. The bigger issues were procedural: the tag
vocabulary was counted on all data, and the CNN threshold was tuned on the test split.

## 7. Exploratory analysis

* **Tags per article:** 19.97 on average (97.7 % of articles have exactly 20).
* **Long tail:** 160,966 distinct tags; in the training split 39.4 % of tags occur once. The 6,704 tags
  used in 2024 cover 99.85 % of articles but only 53.1 % of tag occurrences, so 52.8 % of test tags lie
  inside the vocabulary. This caps recall against all gold tags.
* **Extractiveness:** 86.1 % of tag occurrences appear verbatim in their article. Tag suggestion is
  largely a phrase-selection problem, which motivates the lexical matcher.
* **Co-occurrence:** strong pairs such as P(israel | hezbollah) = 0.91, P(liên bang nga | ukraine) = 0.81,
  P(điểm chuẩn | trúng tuyển) = 0.78.
* **Length:** median 525 syllables after cleaning, 90th percentile 1,175.
* **Topics (the original K-Means, k = 6, now interpreted):** entertainment and technology, government and
  economy, accidents and crime (storms, police), world and markets (Israel, Russia, gold price), sport,
  and university admissions. The cosine silhouette is low (0.024): the topics overlap heavily.

## 8. Preprocessing

The original preprocessing is the base and is applied unchanged (`src/vnnews/legacy.py`):

1. Drop exact duplicates and articles with a single sentence (`underthesea.sent_tokenize`).
2. Keep Vietnamese letters, digits and spaces with the team's original regex; lowercase.
3. Word segmentation: VnCoreNLP as in 2024 when its jar is attached (Kaggle dataset `dataset-vncorenlp`, Java
   installed by the notebook), otherwise the team's underthesea fallback. Kaggle Versions 2–3 used
   the underthesea fallback; Version 4 (the numbers below) uses VnCoreNLP, 9.2 minutes for all articles.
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
| Hybrid | Blend of kNN, lexical and Platt-calibrated Linear SVM scores, weights chosen on validation (an earlier version blended LR instead and lost to SVM alone) | new |
| TextCNN | 2024 architecture (Embedding 50, Conv1D 256, max-pool, Dense 256), GPU notebook; early stopping and threshold on validation | original |
| PhoBERT | GPU notebook, off by default, not run | new |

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

![Original models: reported, reproduced and fixed](reports/figures/reported_original_vs_fixed.png)

**Original protocol, re-run** (90/10 split, seed 23, `predict()`):

| Model | 2024 reported micro-F1 | Re-run micro-F1 | Re-run macro-F1 | Re-run samples-F1 |
|---|---|---|---|---|
| SGDClassifier | 0.214 | 0.220 | 0.087 | 0.177 |
| Logistic Regression | 0.334 | 0.338 | 0.191 | 0.273 |

**2024 CNN notebooks, re-run exactly** (GPU; 90/10 split, 30 epochs, threshold swept on the test split as
in 2024; [`cnn_original_reproduction.csv`](reports/metrics/cnn_original_reproduction.csv)):

| Run | Best threshold (on test) | 2024 micro-F1 | Re-run micro-F1 | 2024 macro-F1 | Re-run macro-F1 |
|---|---|---|---|---|---|
| CNN ver1 (6,704 tags) | 0.20 | 0.448 | 0.448 | 0.362 | 0.337 |
| CNN ver2 (K-Means sample, 10,214 tags) | 0.15 | 0.423 | 0.413 | 0.300 | 0.292 |

**Fixed protocol** (de-duplicated 80/10/10 split, train-only vocabulary, decision tuned on validation,
test scored once; 6,704 tags, 9,779 test articles):

| Model | Decision | micro-F1 | macro-F1 | samples-F1 | Precision | Recall | P@1 | P@5 | Fit (s) |
|---|---|---|---|---|---|---|---|---|---|
| **Hybrid (kNN + lexical + calibrated SVM)** | threshold | **0.599** | **0.526** | **0.567** | 0.577 | 0.623 | 0.899 | 0.737 | – |
| Linear SVM | threshold | 0.588 | 0.519 | 0.555 | 0.568 | 0.610 | 0.900 | 0.728 | 2,825 |
| SGDClassifier | threshold | 0.556 | 0.469 | 0.530 | 0.537 | 0.577 | 0.859 | 0.680 | 836 |
| kNN tag voting | threshold | 0.475 | 0.383 | 0.438 | 0.457 | 0.493 | 0.834 | 0.600 | 126 |
| Logistic Regression | top-10 | 0.460 | 0.331 | 0.445 | 0.473 | 0.448 | 0.816 | 0.630 | 4,198 |
| Lexical match | top-13 | 0.425 | 0.358 | 0.408 | 0.385 | 0.474 | 0.697 | 0.542 | 87 |
| TextCNN (2024 architecture, GPU) | threshold | 0.421 | 0.317 | 0.370 | 0.403 | 0.440 | 0.707 | 0.529 | 3,066 |
| Multinomial NB | top-12 | 0.308 | 0.176 | 0.296 | 0.289 | 0.329 | 0.543 | 0.405 | 406 |
| Popularity (dummy) | threshold | 0.025 | 0.000 | 0.024 | 0.020 | 0.033 | 0.076 | 0.035 | 0 |
| *Logistic Regression, 2024 rule (p ≥ 0.5)* | untuned | 0.324 | 0.174 | 0.259 | 0.814 | 0.202 | | | |
| *SGDClassifier, 2024 rule (score > 0)* | untuned | 0.220 | 0.086 | 0.175 | 0.902 | 0.125 | | | |

The TextCNN row comes from the GPU notebook on the same de-duplicated split (early stopping after 21
epochs, 95% CI 0.416–0.424).

![Model benchmark](reports/figures/reported_model_benchmark.png)

**Is the hybrid really better?** A paired bootstrap over test articles (300 resamples) gives the hybrid
0.599 [0.596, 0.602] and Linear SVM 0.588 [0.585, 0.592]; the intervals do not overlap. The weights
chosen on validation were kNN 0.0, lexical 0.2, calibrated SVM 0.8, so the gain comes from adding the
lexical matcher to the SVM, not from kNN. Every model beats the 2024 decision rule with an interval for
the difference that excludes 0 (hybrid vs LR at p ≥ 0.5: +0.271 to +0.280), except Multinomial NB, which is
significantly worse.

**Ablation (Linear SVM, same 100k feature budget, one change at a time):**

| Text representation | micro-F1 | macro-F1 | Fit (s) |
|---|---|---|---|
| Segmented words (VnCoreNLP), plain TF-IDF (2024) | 0.588 | 0.519 | 2,825 |
| Segmented words (VnCoreNLP), sublinear TF-IDF | 0.602 | 0.535 | 3,063 |
| Syllable 1-2-grams, sublinear TF-IDF | 0.606 | 0.533 | 10,747 |

Sublinear term frequency alone adds +0.014 at almost no cost. Dropping word segmentation for syllable
bigrams adds only +0.003 more and takes 3.5 times as long to train, so segmentation is not where the remaining
error is.

![F1 by tag frequency](reports/figures/reported_f1_by_frequency.png)

Figures are in [`reports/figures/`](reports/figures) and metric tables in
[`reports/metrics/`](reports/metrics).

## 12. Error analysis

* **Rare tags:** per-tag F1 of Linear SVM rises from 0.48 (26–50 training examples) to 0.76 (>1,000).
  Logistic Regression collapses on rare tags (0.16), which is why it ranks below SGD and SVM.
* **Generic tags cause most false positives:** "năm" (691 false positives, precision 0.37), "tp hcm",
  "bão", "học sinh", "hội nghị". These words appear in many articles where editors did not tag them
  (P(tagged | word in text) = 0.12 for "năm").
* **Vocabulary ceiling:** only 52.8 % of test tags are inside the 6,704-tag vocabulary, so recall
  against all gold tags is 0.32 for the best model even though in-vocabulary recall is 0.61.
* **Near-duplicates:** 16.3 % of test articles have a training article with cosine ≥ 0.9 (re-published
  stories). Without them the hybrid scores 0.578 micro-F1 instead of 0.599, so near-duplicates inflate
  the score a little but do not explain it.

## 13. Key findings

1. The 2024 notebooks are reproducible: re-running them gives micro-F1 within 0.006 of the reported values
   for SGD and LR, 0.448 vs 0.448 for CNN ver1 and 0.413 vs 0.423 for CNN ver2.
2. The 2024 models were held back by the decision rule, not by the model class: `predict()` keeps only
   1.4–2.6 tags per article (precision 0.81–0.90, recall 0.12–0.20). Tuning one global threshold on
   validation lifts SGD from 0.220 to 0.556 micro-F1.
3. A Linear SVM on the team's original preprocessing is the best single model (0.588 micro-F1, 0.519
   macro-F1) and is strongest on rare tags. Adding the lexical matcher on top (hybrid) gives 0.599, a
   small but statistically clear gain; sublinear TF-IDF gives a similar +0.012 for free.
4. Editors' tags are mostly extractive (86 %), but simple phrase matching (0.425) is far behind learned
   models because many matching phrases are not tagged.
5. Leakage through exact duplicates in the old split was small (0.27 % of test); near-duplicates are more
   common (16 %) and are reported separately.
6. The 2024 CNN's 0.448 was optimistic: with early stopping and the threshold chosen on validation the
   same architecture scores 0.421 (P@1 0.71), below SGD, SVM and the hybrid, after 51 GPU minutes of training.
7. The 2024 "knowledge mining" check (do person names in an article appear among its tags?) reported 0 %
   because it compared single characters with tags. Fixed, 67 % of sampled articles that mention a person
   have that name as a tag ([`knowledge_mining_person_names.csv`](reports/metrics/knowledge_mining_person_names.csv)).

## 14. Recommendations

* Use the model as a **ranked suggestion list** for editors: at P@1 = 0.90 and P@5 = 0.73 the first
  suggestions are usually right, while the full predicted set needs review.
* Always tune the decision rule on held-out data; it mattered more than the choice of model.
* Normalise tags (synonyms such as "tp hcm" and "thành phố hồ chí minh") and add a stop-list of generic
  tags before training; generic tags produce most false positives.
* Extend the vocabulary or add keyphrase extraction: half of the editors' tags are outside the 6,704 most
  frequent ones.

## 15. Limitations

* Tags are free-text editor keywords, not a curated taxonomy; near-synonyms count as different labels.
* Only the 6,704 most frequent tags are modelled, so recall against all gold tags has a ceiling.
* One random split. Bootstrap intervals cover test-set sampling only, not split or seed variation.
* Versions 2–3 used the underthesea fallback; Version 4 uses VnCoreNLP like 2024. Headline numbers moved by
  under 0.005 between the two segmenters.
* Some error-analysis examples (false-positive counts per tag) were read from Version 2 logs.
* The course test file is unlabelled; results are not comparable to the 2024 class leaderboard.
* No publication dates, so no time-based split.

## 16. Future work

* Run PhoBERT (already in the GPU notebook, off by default) under the fixed protocol.
* Canonicalise tags (synonyms, abbreviations) before training.
* Keyphrase extraction for tags outside the vocabulary; per-label thresholds for frequent tags.

## 17. How to run

**Kaggle (recommended).** Create a notebook from `notebooks/00_complete_analysis.ipynb`, add the dataset
`phngkhinguyn/dddm-dataset-public` (and optionally a dataset holding `VnCoreNLP-1.1.1.jar` with its `models/`), turn Internet on (to install underthesea, vncorenlp and Java), then *Save Version →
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
│   ├── 01_gpu_deep_learning.ipynb   # GPU: 2024 CNN re-runs + TextCNN on fixed protocol (+ optional PhoBERT)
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
