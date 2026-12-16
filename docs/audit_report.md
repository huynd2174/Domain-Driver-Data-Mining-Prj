# Repository audit: before and after the 2026 upgrade

Audit date: 2026-12-16. Audited state: `main` at `ec7f3ca` (README update, May 2025; notebooks from
December 2024).

## 1. What the repository contained

| Area | Finding |
|---|---|
| Structure | 7 notebooks in `model/`, HTML exports, three stopword lists, a Vietnamese README. No `src/`, tests or CI. |
| Data | Not included. Notebooks read from four different locations (`../data/`, `../dataset/`, `../input/dataset-preprocessed/`, `../input/dataset-preprocessed-11pm/`). |
| Task | Keyword-tag prediction for ~99.9k Vietnamese articles, ~20 editor tags each, 160,939 distinct raw tags. Models used the 6,704 most frequent tags. |
| Pipeline | Preprocessing notebooks must run first (VnCoreNLP Java server + underthesea fallback), writing timestamped CSVs that the model notebooks read. |
| Dependencies | `requirements.txt` pinned 170 packages from a macOS virtualenv (incl. `appnope`, TensorFlow 2.16) although TensorFlow was not needed for the ML notebook. |
| Results | LR micro-F1 0.334, SGD 0.214, CNN 0.448 (reported in `solution_compare.ipynb`). |
| History | Single visible commit on `main`; team project (3 students). |

## 2. Technical issues found

| # | Issue | Where | Impact |
|---|---|---|---|
| 1 | **Duplicates not removed before splitting.** 1,090 rows repeat a content that already appears earlier (98,760 unique contents in 99,850 rows); only exact (content, tags) duplicates were dropped, so the same text with different tag lists stayed in the data. | `train_data_preprocessed.ipynb` | Same article can be in train and test → optimistic scores. |
| 2 | **Label vocabulary built on the full dataset** before the train/test split. | `sol_with_ml.ipynb`, CNN notebooks | Mild test-label leakage into model design. |
| 3 | **CNN threshold tuned on the test split**, which was also the Keras `validation_data` during training. | `sol_with_cnn_ver1.ipynb`, `sol-with-cnn-ver2.ipynb` | Reported CNN F1 (0.448) is optimistically biased; not comparable with LR. |
| 4 | **LR/SGD evaluated at the default 0.5 threshold** while CNN used a tuned threshold. | `sol_with_ml.ipynb` vs CNN | Unfair comparison; the "CNN beats LR" conclusion is not supported. |
| 5 | Keras `accuracy` (subset accuracy ≈ 0) used as training metric for multi-label output. | CNN notebooks | Uninformative monitoring. |
| 6 | Padding to the longest article (8,185 tokens) and predicting one article at a time (43,903 `predict` calls). | CNN notebooks | Very slow inference, memory heavy. |
| 7 | CNN ver2 subsamples 75% of the data via K-Means "stratification", then reports a lower F1 on a different label set (10,214 tags) and compares it with ver1. | `sol-with-cnn-ver2.ipynb`, `solution_compare.ipynb` | Apples-to-oranges comparison. |
| 8 | README claims Random Forest and SVM experiments that do not exist in the notebooks, and says CNN is best without numbers. | `README.md` | Documentation inaccurate. |
| 9 | No fixed seeds for Keras, no saved metrics, no tests; notebooks depend on each other's CSV outputs with hard-coded timestamped names. | all | Not reproducible. |

## 3. Score before the upgrade (out of 100)

| Criterion | Max | Score | Reason |
|---|---|---|---|
| Data Analysis | 25 | 10 | Tag frequency and coverage analysis exist; no length, duplicate, co-occurrence, n-gram or topic analysis; "knowledge mining" section unfinished. |
| Business Understanding | 15 | 3 | No problem framing or use case beyond "classify articles". |
| Technical Implementation | 15 | 6 | Working preprocessing and models, but leakage issues 1–4 and unfair comparison. |
| Data Visualization | 15 | 4 | Default Matplotlib plots, word cloud; no annotations or interpretation. |
| Reproducibility | 10 | 2 | Data missing, inconsistent paths, Java dependency, notebook chain. |
| Documentation | 10 | 4 | Vietnamese README with inaccurate claims; no methodology or data dictionary. |
| Portfolio Value | 10 | 4 | Interesting task, but results cannot be defended in an interview. |
| **Total** | **100** | **33** | |

## 4. Score after the upgrade

__AFTER__
