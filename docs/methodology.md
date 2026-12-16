# Methodology

## Problem formulation

Each article *d* has a set of editor tags *T(d)*. We learn a scoring function *s(d, t)* for every tag *t*
in a fixed vocabulary *V* and turn scores into a predicted set with a decision rule. This is extreme
multi-label classification: |V| is in the thousands, each article has ~20 positives, and the label
frequency distribution is a power law.

## Pipeline

```mermaid
flowchart LR
    A[articles_training.tsv] --> B[clean_text<br/>NFC + tone canonicalisation<br/>strip URLs, punctuation]
    B --> C[fingerprint and merge duplicates<br/>union of tags]
    C --> D[drop stubs < 20 words]
    D --> E[80/10/10 split, seed 42]
    E --> F[label vocab: top-K train tags]
    E --> G[TF-IDF 1-2 gram syllables<br/>fit on train]
    F & G --> H[scorers: dummy, NB, LR, SVM,<br/>kNN voting, lexical, hybrid]
    H --> I[tune threshold / top-k on val]
    I --> J[score test once]
    J --> K[metrics, per-label, error analysis]
```

## Leakage controls

| Risk | Control |
|---|---|
| Same article in train and test | Duplicates are detected on the cleaned text and merged *before* splitting; near-duplicates (cosine ≥ 0.9) that survive are measured and reported separately. |
| Label vocabulary from test data | Vocabulary built from the training split only. |
| Vectoriser statistics from test data | TF-IDF fitted on training text only. |
| Threshold chosen on test | Thresholds, top-k, and blend weights are tuned on the validation split; test is scored once. |

## Text representation

Vietnamese is written with spaces between *syllables*, and most words have two syllables. Instead of a
segmenter (VnCoreNLP needs Java; pyvi/underthesea are not on Kaggle by default) we use syllable unigrams
and bigrams in TF-IDF, which captures most two-syllable words and common collocations. Sublinear tf and
`max_df = 0.5` reduce the weight of very common syllables, so no stopword list is needed for modelling.

## Models

* **Popularity (dummy):** constant scores equal to the training prevalence of each tag.
* **Multinomial Naive Bayes, Logistic Regression, Linear SVM:** one binary classifier per tag
  (`OneVsRestClassifier`), trained in parallel.
* **kNN tag voting:** cosine similarity on TF-IDF, k = 30 neighbours, weights sim². Predicts any tag seen
  in the neighbourhood; no training cost.
* **Lexical match:** finds vocabulary tags that occur as whole phrases in the article and scores them by
  P(tag assigned | phrase occurs), estimated on the training split with add-one smoothing.
* **Hybrid:** convex combination of kNN, lexical and LR probability scores; weights chosen by grid search
  on validation micro-F1.

## Decision rules

For every model both a global probability/score threshold and a fixed top-k are tuned on validation; the
rule with the higher validation micro-F1 is applied to test. The 2024 setting (LR with `predict()`, i.e.
threshold 0.5) is also reported to quantify the effect of tuning.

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
