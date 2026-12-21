# Methodology

## Problem formulation

Each article *d* has a set of editor tags *T(d)*. We learn a scoring function *s(d, t)* for every tag *t*
in a fixed vocabulary *V* and turn scores into a predicted set with a decision rule. This is extreme
multi-label classification: |V| is in the thousands, each article has ~20 positives, and the label
frequency distribution is a power law.

## Pipeline

```mermaid
flowchart LR
    A[articles_training.tsv] --> B[original preprocessing<br/>legacy.py: regex, segmentation,<br/>custom stopwords, tag normalisation]
    B --> C[Part A: original protocol re-run<br/>90/10 split seed 23, top-6,704 tags,<br/>TF-IDF 100k, OvR SGD / LR, predict]
    B --> D[Part B: fingerprint duplicates<br/>merge groups, union of tags]
    D --> E[drop stubs < 20 words]
    E --> F[80/10/10 split, seed 42]
    F --> G[label vocab: top-6,704 train tags<br/>TF-IDF 100k fit on train]
    G --> H[scorers: popularity, SGD, LR, NB, SVM,<br/>kNN voting, lexical, hybrid]
    H --> I[tune threshold / top-k on val]
    I --> J[score test once]
    J --> K[metrics, per-label, error analysis]
```

## Leakage controls

| Risk in the 2024 protocol | Control |
|---|---|
| Same article in train and test (copies that differ in case, punctuation or tags survive exact-duplicate removal) | Duplicates are detected on the normalised text and merged *before* splitting; near-duplicates (cosine >= 0.9) that survive are measured and reported separately. |
| Label vocabulary from all data, including test | Vocabulary built from the training split only. |
| Threshold chosen on test (CNN notebook) | Thresholds, top-k and blend weights are tuned on the validation split; test is scored once. |

## Text representation

The team's preprocessing is kept: Vietnamese syllables are joined into words by a segmenter
(VnCoreNLP in 2024, its underthesea fallback here because VnCoreNLP needs Java), the custom dash
stopword list is removed, and `TfidfVectorizer(max_features=100000)` is fitted on the result. An ablation
compares this with syllable 1-2-gram TF-IDF without segmentation (`ablation_text_representation.csv`).

## Models

* **Popularity (dummy):** constant scores equal to the training prevalence of each tag.
* **SGDClassifier, Logistic Regression (original), Multinomial NB, Linear SVM (new):** one binary
  classifier per tag. Training is streamed in chunks of tags that return only score columns
  (`OvRLinear.fit_score`), because `OneVsRestClassifier` keeps all 6,704 fitted estimators in memory
  (the first Kaggle run ran out of memory this way).
* **kNN tag voting:** cosine similarity on TF-IDF, k = 30 neighbours, weights sim^2.
* **Lexical match:** finds vocabulary tags that occur as whole phrases in the article and scores them by
  P(tag assigned | phrase occurs), estimated on the training split with smoothing.
* **Hybrid:** convex combination of kNN, lexical and Linear SVM scores. SVM decision values are mapped
  to [0, 1] with one Platt sigmoid fitted on validation cells; weights are chosen by grid search on
  validation micro-F1. (Kaggle Version 2 blended LR probabilities instead; that blend scored 0.527 and
  lost to Linear SVM alone, 0.588.)

## Decision rules

For every model both a global score threshold and a fixed top-k are tuned on validation; the rule with
the higher validation micro-F1 is applied to test. The 2024 rules (`predict()`: decision 0 for SGD,
probability 0.5 for LR) are also reported to show the effect of tuning.

## Metrics

| Metric | Meaning here |
|---|---|
| micro-F1 | F1 over all (article, tag) decisions; dominated by frequent tags. Main metric. |
| macro-F1 | Mean of per-tag F1 over tags present in the test split; rewards rare-tag performance. |
| weighted-F1 | Per-tag F1 weighted by test support. |
| samples-F1 | Mean of per-article F1; what one editor experiences on one article. |
| Jaccard (samples) | Mean per-article intersection over union. |
| Hamming loss | Share of wrong (article, tag) cells; near zero for every model because labels are sparse, so it is shown but not used to rank models. |
| P@k / R@k | Precision / recall of the top-k ranked tags, independent of the threshold. |
| recall vs all gold | True positives divided by *all* gold tags, including those outside the vocabulary. |

## Error analysis

* per-label F1 by training-frequency bucket;
* 2×2 confusion matrices for selected tags;
* most frequent false-positive and false-negative tags, with the tag's lexical precision;
* per-article F1 by length and by how extractive its tags are;
* qualitative review of the worst articles;
* F1 with and without train near-duplicates.
