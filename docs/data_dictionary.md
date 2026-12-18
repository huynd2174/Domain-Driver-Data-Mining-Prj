# Data dictionary

## Raw files (course dataset, not in the repository)

| File | Column | Type | Description |
|---|---|---|---|
| `articles_training.tsv` | `content` | text | Full article body in Vietnamese (no title, no URL, no date). |
| | `tags` | text | Comma-separated editor keyword tags, about 20 per article. Mixed case, free text. |
| `articles_testing.tsv` | `content` | text | Unlabelled articles for the course leaderboard. |

## Derived columns (`vnnews.dataset.prepare`)

| Column | Description |
|---|---|
| `text` | `content` lower-cased, NFC-normalised, tone placement canonicalised (`hòa`→`hoà`), URLs/e-mails/punctuation removed. |
| `fp` | MD5 fingerprint of `text`; equal fingerprints are treated as duplicates. |
| `tag_list` | Parsed tags, cleaned with the same function as `text`, de-duplicated within the article. For merged duplicates this is the union of the copies' tags. |
| `n_words` | Number of whitespace tokens (syllables) in `text`. |
| `n_tags` | Number of tags in `tag_list`. |
| `tag_in_text_share` | Share of the article's tags that occur verbatim (as a whole phrase) in `text`. |
| `split` | `train` / `val` / `test` (80/10/10, seed 42). |

## Model artefacts

| Object | Description |
|---|---|
| `vocab` | The `TOP_K_LABELS` most frequent training tags with frequency ≥ 2. |
| `Y*` | Sparse binary label matrices (articles × vocab). Out-of-vocabulary tags are dropped. |
| `X*` | TF-IDF matrices (syllable 1–2-grams, fitted on train). |

## Output files

| File | Content |
|---|---|
| `reports/metrics/data_quality.csv` | Data-quality checks and counts. |
| `reports/metrics/benchmark_test.csv` | All test metrics per model. |
| `reports/metrics/f1_by_frequency_bucket.csv` | Mean per-label F1 by training-frequency bucket. |
| `reports/metrics/per_label_*.csv` | Per-label precision / recall / F1 for the best model. |
| `reports/metrics/nmf_topics.csv` | NMF topic terms and shares. |
| `reports/metrics/summary.json` | Run configuration, tuned decision rules and headline metrics. |
