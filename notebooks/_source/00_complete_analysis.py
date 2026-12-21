# %% [markdown]
# # Vietnamese News Analytics and Multi-label Tag Classification
#
# **Author:** Duc Huy Nguyen. **Original project (Dec 2024):** Phung Khoi Nguyen, Nguyen Duc Manh,
# Nguyen Duc Huy, course *Domain-Driven Data Mining*, VNU University of Engineering and Technology.
# **This notebook (Dec 2026):** upgrade of the team's pipeline; CPU-only, runs with *Run All* on Kaggle.
#
# ## 1. Project overview
#
# Vietnamese online newspapers attach about twenty editor-written keyword tags to every article
# ("giá vàng", "liên bang nga", "điểm chuẩn", ...). The 2024 course project trained models that read an
# article and predict its tags (multi-label classification over the 6,704 most frequent tags).
#
# This notebook **starts from the original code and builds on it**:
#
# | Part | What it does | Source in the original repo |
# |---|---|---|
# | A. Original pipeline, re-run | duplicate/single-sentence filtering, VnCoreNLP/underthesea word segmentation with the team's custom stopwords, tag analysis, 6,704-tag vocabulary, TF-IDF(100k) + One-vs-Rest SGD and Logistic Regression, original metrics | `train_data_preprocessed.ipynb`, `dataset_analysis.ipynb`, `sol_with_ml.ipynb` |
# | B. Data audit | what the original filtering missed (normalised duplicates, conflicting tags) and how much of it leaks across the original split | new |
# | C. Extended EDA | length, long tail, coverage, co-occurrence, extractiveness, n-grams, K-Means clusters (the original clustering, now interpreted) | extends `dataset_analysis.ipynb` |
# | D. Fixed protocol + new models | same preprocessed text and same models, but de-duplicated split, train-only vocabulary, validation-tuned thresholds; plus Naive Bayes, Linear SVM, kNN tag voting, lexical matcher, hybrid | fixes `sol_with_ml.ipynb`, `sol_with_cnn_*.ipynb` |
# | E. Error analysis | per-label, per-frequency, per-article, near-duplicate leakage | new |
#
# The team's CNN (`sol_with_cnn_ver1.ipynb`) needs a GPU; it is re-implemented with the same
# architecture and the fixed protocol in `01_gpu_deep_learning.ipynb`.
#
# ## 2. Business context
#
# For a newsroom the useful output is a short ranked list of tag *suggestions* that an editor accepts or
# rejects: precision says how many suggestions are right, recall how many of the editor's tags are
# recovered. A model that only learns frequent tags is of limited use, so macro-F1 and results per tag
# frequency are reported next to micro-F1.
#
# ## 3. Research questions
#
# 1. Can the 2024 results be reproduced from the original code?
# 2. How much do duplicates and the evaluation protocol change the picture?
# 3. What does the tag space look like, and how extractive are editor tags?
# 4. Which model family works best under a fair protocol, and how much does threshold tuning matter?
# 5. Where and why do the models fail?

# %% [markdown]
# ## 4. Dataset description
#
# | File | Rows | Columns | Source |
# |---|---|---|---|
# | `articles_training.tsv` | 99,850 | `content`, `tags` (comma-separated) | course dataset, public on Kaggle as `phngkhinguyn/dddm-dataset-public` (ODbL) |
# | `articles_testing.tsv` | 43,903 | `content` | unlabelled course leaderboard set (optional) |
#
# Attach the Kaggle dataset (see `docs/kaggle_guide.md`) or put the file in `data/raw/`.

# %% [markdown]
# ## 5. Environment setup
#
# Core libraries ship with the Kaggle image. The original preprocessing needs a Vietnamese word
# segmenter: the team used VnCoreNLP (Java server) with **underthesea** as fallback. The setup cell
# installs underthesea when internet is enabled; otherwise it tries pyvi, and as a last resort keeps
# syllables (the run log states which one was used).

# %%
import os, sys, json, time, random, warnings, subprocess, importlib
from pathlib import Path

FAST_MODE = os.environ.get("VNNEWS_FAST", "0") == "1"   # True: quick smoke run on a sample
SEED = 42
SAMPLE_DOCS = 6000 if FAST_MODE else None
TOP_K_LABELS = 500 if FAST_MODE else 6704              # 6,704 = the original label space
N_JOBS = os.cpu_count() or 4

random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)
warnings.filterwarnings("ignore")

SEG_PREFER = ("vncorenlp", "underthesea", "pyvi")      # the 2024 order: VnCoreNLP, then underthesea
if not FAST_MODE:
    for pkg in ("underthesea", "vncorenlp"):
        if importlib.util.find_spec(pkg) is None:
            r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], capture_output=True, text=True)
            print(f"pip install {pkg} ->", "ok" if r.returncode == 0 else r.stderr[-300:])
    import shutil
    if shutil.which("java") is None:   # VnCoreNLP is a Java program
        r = subprocess.run("apt-get -qq update && apt-get -qq install -y default-jre-headless", shell=True,
                           capture_output=True, text=True)
        print("install Java ->", "ok" if shutil.which("java") else r.stderr[-300:])

for cand in [Path.cwd() / "src", Path.cwd().parent / "src", Path("/kaggle/working/src")]:
    if (cand / "vnnews").exists():
        sys.path.insert(0, str(cand))
        break

# %%
# __EMBED_VNNEWS__  (replaced by scripts/build_notebook.py with the package source)

# %%
import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib.pyplot as plt
from collections import Counter
from sklearn import metrics
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MultiLabelBinarizer

import vnnews
from vnnews import data_loader, dataset, labels as lab, text as vtext, evaluation as ev, models as M, viz, legacy

np.random.seed(SEED)
viz.set_style()
OUT = data_loader.output_dir()
FIG = OUT / "figures"; FIG.mkdir(exist_ok=True)
MET = OUT / "metrics"; MET.mkdir(exist_ok=True)
SEG_NAME, _ = legacy.get_segmenter(SEG_PREFER)
print("vnnews", vnnews.__version__, "| FAST_MODE =", FAST_MODE, "| segmenter =", SEG_NAME, "| cpus =", N_JOBS)

# %% [markdown]
# ## 6. Data loading

# %%
train_path = data_loader.find_training_file()
test_path = data_loader.find_file(data_loader.TEST_FILE)
assert train_path is not None, "articles_training.tsv not found - attach the dataset (see docs/kaggle_guide.md)"
print("train file:", train_path); print("test file :", test_path)
raw = data_loader.read_articles(train_path)
if SAMPLE_DOCS:
    raw = raw.sample(min(SAMPLE_DOCS, len(raw)), random_state=SEED).reset_index(drop=True)
print(raw.shape)
raw.head(3)

# %%
pkg_dir = str(Path(vnnews.__file__).parent)
sw_roots = ("vietnamese-stopwords", "../vietnamese-stopwords", pkg_dir, "/kaggle/input")
sw_custom_path = data_loader.find_file("vietnamese-stopwords-dash-custom.txt", roots=sw_roots)
sw_plain_path = data_loader.find_file("vietnamese-stopwords.txt", roots=sw_roots)
STOP_ORIGINAL = legacy.load_original_stopwords(sw_custom_path)    # used by the original preprocessing
STOP_PLAIN = vtext.load_stopwords(sw_plain_path)                  # used only for n-gram EDA
print(f"{len(STOP_ORIGINAL):,} original custom stopwords | {len(STOP_PLAIN):,} plain stopwords")

# %% [markdown]
# # Part A. The original 2024 pipeline, re-run
#
# ## 7. Original data cleaning and preprocessing (`train_data_preprocessed.ipynb`)
#
# Exactly as in the original notebook: check missing values, drop exact duplicate rows, drop articles
# with a single sentence, then segment words, remove the custom stopwords and lower-case. Tags become
# `lower_case_with_underscores`.

# %%
print("missing values:\n", raw.isna().sum().to_string())
n_exact = int(raw.duplicated().sum())
orig = raw.drop_duplicates(keep="first")
t0 = time.perf_counter()
orig = orig[orig["content"].map(legacy.is_paragraph)].reset_index(drop=True)
print(f"exact duplicate rows dropped: {n_exact:,} | single-sentence articles dropped: "
      f"{len(raw) - n_exact - len(orig):,} | remaining: {len(orig):,} ({time.perf_counter() - t0:.0f}s)")

# %%
t0 = time.perf_counter()
orig["preprocessed_content"] = legacy.preprocess_many(orig["content"], STOP_ORIGINAL, n_jobs=N_JOBS, prefer=SEG_PREFER)
orig["preprocessed_tags"] = orig["tags"].map(legacy.preprocess_tags)
seg_time = time.perf_counter() - t0
len_before = orig["content"].str.len().mean(); len_after = orig["preprocessed_content"].str.len().mean()
print(f"segmentation ({SEG_NAME}) on {len(orig):,} articles: {seg_time / 60:.1f} min")
print(f"average length before / after preprocessing: {len_before:,.1f} / {len_after:,.1f} characters "
      f"(2024 notebook: 2,886.9 / 1,875.2)")
orig[["preprocessed_content", "preprocessed_tags"]].head(3)

# %% [markdown]
# ### 7.1 Original test-set preprocessing (`test_data_preprocessed.ipynb`)
#
# The course also gave an unlabelled `articles_testing.tsv` (43,903 articles) for the class
# leaderboard. The original notebook applies the same content preprocessing to it (no row filtering).
# It is processed here when the file is attached; it has no tags, so it is only used to write the
# prediction files that the 2024 notebooks produced.

# %%
unl = None
if test_path is not None:
    unl = data_loader.read_articles(test_path)
    if SAMPLE_DOCS:
        unl = unl.head(min(SAMPLE_DOCS // 4, len(unl))).reset_index(drop=True)
    t0 = time.perf_counter()
    unl["preprocessed_content"] = legacy.preprocess_many(unl["content"].fillna(""), STOP_ORIGINAL, n_jobs=N_JOBS, prefer=SEG_PREFER)
    print(f"unlabelled test articles: {len(unl):,} | preprocessing {time.perf_counter() - t0:.0f}s | "
          f"avg length before/after: {unl['content'].str.len().mean():,.1f} / {unl['preprocessed_content'].str.len().mean():,.1f}")
else:
    print("articles_testing.tsv not attached: skipping the unlabelled test set (prediction files are not written)")

# %% [markdown]
# ## 8. Original tag analysis (`dataset_analysis.ipynb`)

# %%
orig["tag_count"] = orig["tags"].map(lambda x: len(x.split(",")))
tag_cv = CountVectorizer(tokenizer=lambda x: x.split(","), token_pattern=None)
tag_bow = tag_cv.fit_transform(orig["tags"])
tag_freq_all = np.asarray(tag_bow.sum(axis=0)).ravel()
order_all = np.argsort(-tag_freq_all)
print(f"articles: {tag_bow.shape[0]:,} | distinct tags: {tag_bow.shape[1]:,}")
print(f"tags per article: min {orig.tag_count.min()}, mean {orig.tag_count.mean():.2f}, max {orig.tag_count.max()}")
for thr in (2, 40, 60):
    print(f"tags used >= {thr} times: {(tag_freq_all >= thr).sum():,}")
covered = (tag_bow[:, order_all[:legacy.ORIGINAL_TOP_TAGS]].sum(axis=1).A1 > 0).mean()
print(f"articles covered by the top {legacy.ORIGINAL_TOP_TAGS:,} tags: {covered:.3%} (2024 notebook: 99.847%)")

# %% [markdown]
# ### 8.1 The original tag-frequency charts, word cloud and coverage curve
#
# Same charts as `dataset_analysis.ipynb` (frequency of every tag sorted, top 100, top 20, word cloud,
# share of articles covered by the top-n tags), drawn in the project style.

# %%
tag_names = tag_cv.get_feature_names_out()
sorted_counts = tag_freq_all[order_all]
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(sorted_counts, color=viz.PALETTE[0], lw=2)
axes[0].set(title="All tags: occurrences, sorted", xlabel="tag rank", ylabel="occurrences", yscale="log")
axes[1].plot(sorted_counts[:100], color=viz.PALETTE[0], lw=2, marker="o", ms=3)
axes[1].set(title="Top 100 tags", xlabel="tag rank", ylabel="occurrences")
top20 = pd.Series(sorted_counts[:20], index=tag_names[order_all[:20]])
axes[2].barh(top20.index[::-1], top20.values[::-1], color=viz.PALETTE[0])
axes[2].set(title="Top 20 tags", xlabel="occurrences"); axes[2].grid(axis="y", visible=False)
fig.tight_layout(); viz.save(fig, "00a_original_tag_frequency", FIG); plt.show()
top20.to_frame("occurrences")

# %%
try:
    from wordcloud import WordCloud
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "wordcloud"], capture_output=True)
    from wordcloud import WordCloud
wc = WordCloud(width=1600, height=800, background_color="white", colormap="Blues", random_state=SEED)
wc = wc.generate_from_frequencies(dict(zip(tag_names, tag_freq_all.astype(float))))
fig, ax = plt.subplots(figsize=(12, 6)); ax.imshow(wc, interpolation="bilinear"); ax.axis("off")
ax.set_title("Word cloud of editor tags (the original notebook's chart)")
viz.save(fig, "00b_original_tag_wordcloud", FIG); plt.show()

# %%
cov_n, cov_pct = legacy.coverage_curve(tag_bow, step=100 if tag_bow.shape[1] > 1000 else 5)
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(cov_n, cov_pct, color=viz.PALETTE[0], lw=2)
ax.axvline(legacy.ORIGINAL_TOP_TAGS, color=viz.MUTED, ls=":", lw=1.2)
ax.text(legacy.ORIGINAL_TOP_TAGS * 1.02, min(cov_pct, default=0) + 1, f"{legacy.ORIGINAL_TOP_TAGS:,} tags", color=viz.MUTED)
ax.set(xscale="log", xlabel="number of most frequent tags kept", ylabel="% of articles with >= 1 kept tag",
       title="Original coverage curve: articles covered by the top-n tags")
fig.tight_layout(); viz.save(fig, "00c_original_coverage_curve", FIG); plt.show()
idx66 = cov_n.index(6700) if 6700 in cov_n else None
if idx66 is not None:
    print(f"top 6,700 tags (original printout index 66): {cov_pct[idx66]}% of articles covered (2024 notebook: 99.847%)")
n_unc = int((tag_bow[:, order_all[:8000]].sum(axis=1).A1 == 0).sum())
print(f"articles with none of the top 8,000 tags: {n_unc} of {tag_bow.shape[0]:,} (2024 notebook: 101 of 97,846)")
print(f"total tags {tag_bow.shape[1]:,} | tags used for training {legacy.ORIGINAL_TOP_TAGS:,} "
      f"({legacy.ORIGINAL_TOP_TAGS / tag_bow.shape[1]:.3%}; 2024 notebook: 6,704 of 160,939 = 4.166%)")

# %% [markdown]
# ### 8.2 Original "knowledge mining": are person names in the text used as tags?
#
# `dataset_analysis.ipynb` asked: *if a person's name appears in an article, is it extracted into the
# tags?* It clustered articles with K-Means (k = 6 on `CountVectorizer(max_features=10000)`), drew a
# 1.1 % sample stratified by cluster, ran underthesea NER, and checked whether any person name was a tag.
# The notebook marked this section "not successful": it reported 0 % for 947 articles with names.
#
# Re-run exactly, the cause is visible: `check_nouns_in_tags` loops over the comma-joined *string* of
# names, i.e. over single characters, which never equal a whole tag. The fixed version keeps full
# `B-PER` + `I-PER` spans (the merging logic the team wrote in the notebook's last cell) and matches
# them case-insensitively against the tags.

# %%
km_cv = CountVectorizer(max_features=10000)
km_X = km_cv.fit_transform(orig["preprocessed_content"])
km = KMeans(n_clusters=6, random_state=42, n_init=10)
orig["km_cluster_2024"] = km.fit_predict(km_X)
print("cluster sizes (CountVectorizer + K-Means, as in 2024):", orig["km_cluster_2024"].value_counts().to_dict())
sampled = legacy.stratified_cluster_sample(orig, "km_cluster_2024", frac=0.011, seed=42)
print(f"stratified sample: {len(sampled):,} articles (2024 notebook: 1,077)")

# %%
ner_ok = True
try:
    from underthesea import ner  # noqa: F401
    t0 = time.perf_counter()
    sampled["people_name"] = [legacy.extract_person_names_original(c) for c in sampled["content"]]
    sampled["people_names_fixed"] = [legacy.extract_person_names_fixed(c) for c in sampled["content"]]
    print(f"NER on {len(sampled):,} articles: {time.perf_counter() - t0:.0f}s")
except Exception as e:  # NER needs underthesea; skip cleanly otherwise
    ner_ok = False
    print("underthesea NER unavailable, knowledge-mining step skipped:", repr(e)[:200])

if ner_ok:
    sampled["tags_list"] = sampled["tags"].fillna("").apply(lambda x: [t.strip() for t in x.split(",")])
    sampled["in_tag_2024"] = [legacy.name_in_tags_original(n, t) for n, t in zip(sampled["people_name"], sampled["tags_list"])]
    sampled["in_tag_fixed"] = [legacy.name_in_tags_fixed(n, t) for n, t in zip(sampled["people_names_fixed"], sampled["tags_list"])]
    has_name = sampled["people_names_fixed"].map(len) > 0
    n_names = int(sampled["people_names_fixed"].map(len).sum())
    n_names_tagged = int(sum(sum(nm.lower() in {t.lower() for t in tl} for nm in names)
                             for names, tl in zip(sampled["people_names_fixed"], sampled["tags_list"])))
    km_res = pd.DataFrame({
        "2024 code": [len(sampled), int((sampled["people_name"].str.len() > 0).sum()), int(sampled["in_tag_2024"].sum()),
                      sampled["in_tag_2024"].mean() * 100, np.nan],
        "fixed check": [len(sampled), int(has_name.sum()), int(sampled["in_tag_fixed"].sum()),
                        sampled.loc[has_name, "in_tag_fixed"].mean() * 100, n_names_tagged / max(n_names, 1) * 100],
    }, index=["articles in sample", "articles with a person name in the text", "articles where a name is also a tag",
              "% of articles with a name where a name is a tag", "% of all extracted names that are tags"])
    km_res.to_csv(MET / "knowledge_mining_person_names.csv")
    display(km_res.round(1))
    ex = sampled.loc[sampled["in_tag_fixed"], ["people_names_fixed", "tags"]].head(5)
    for names, tags in zip(ex["people_names_fixed"], ex["tags"]):
        print("names:", ", ".join(names[:5]), "| tags:", tags[:120])

# %% [markdown]
# ## 9. Original modelling protocol (`sol_with_ml.ipynb`)
#
# Same code path as 2024: the 6,704 most common *preprocessed* tags counted on the whole dataset, a
# 90/10 random split with `random_state=23`, `TfidfVectorizer(max_features=100000)` and
# `OneVsRestClassifier(SGDClassifier())` / `OneVsRestClassifier(LogisticRegression())`, scored with
# `predict()` (threshold 0.5 / sign of the decision function).
#
# **2024 reported results:** SGD micro-F1 0.214, macro-F1 0.084, samples-F1 0.171;
# LR micro-F1 0.334, macro-F1 0.191, samples-F1 0.267.

# %%
all_tags = [t for tags in orig["preprocessed_tags"].str.split(",") for t in tags]
common = set(t for t, _ in Counter(all_tags).most_common(TOP_K_LABELS))
filtered = orig["preprocessed_tags"].str.split(",").map(lambda ts: [t for t in ts if t in common])
mlb = MultiLabelBinarizer(sparse_output=True)
Y_orig = mlb.fit_transform(filtered).tocsr()
Xo_tr, Xo_te, Yo_tr, Yo_te, io_tr, io_te = train_test_split(
    orig["preprocessed_content"], Y_orig, np.arange(len(orig)), test_size=legacy.ORIGINAL_TEST_SIZE,
    random_state=legacy.ORIGINAL_SPLIT_SEED)
vec_o = TfidfVectorizer(max_features=legacy.ORIGINAL_TFIDF_MAX_FEATURES)
Xo_tr_v = vec_o.fit_transform(Xo_tr); Xo_te_v = vec_o.transform(Xo_te)

def original_report(name, Y_true, Y_pred, fit_s):
    return {"model": name, "subset_accuracy": metrics.accuracy_score(Y_true, Y_pred),
            "samples_f1": metrics.f1_score(Y_true, Y_pred, average="samples", zero_division=0),
            "macro_f1 (all labels)": metrics.f1_score(Y_true, Y_pred, average="macro", zero_division=0),
            "micro_f1": metrics.f1_score(Y_true, Y_pred, average="micro", zero_division=0),
            "hamming_loss": metrics.hamming_loss(Y_true, Y_pred), "fit_s": round(fit_s, 1)}

# OneVsRestClassifier(...).predict() == per-tag decision_function > 0 (SGD) / predict_proba >= 0.5 (LR).
# M.OvRLinear computes exactly those per-tag scores without keeping 6,704 fitted models in memory.
# predict_and_save_tags(): the 2024 notebooks also wrote clf_sgdc_result.tsv / clf_lr_result.tsv for
# the unlabelled course test set (tags = predicted labels, "_" turned back into spaces).
Xo_unl = vec_o.transform(unl["preprocessed_content"]) if unl is not None else None
repro = []
for name, est, cut, out_name in [("SGDClassifier (2024 config)", SGDClassifier(random_state=SEED), 0.0, "clf_sgdc_result.tsv"),
                                  ("LogisticRegression (2024 config)", LogisticRegression(), 0.5, "clf_lr_result.tsv")]:
    t0 = time.perf_counter()
    evals = [Xo_te_v] + ([Xo_unl] if Xo_unl is not None else [])
    S_all = M.OvRLinear(est, name, N_JOBS).fit_score(Xo_tr_v, Yo_tr, evals)
    fit_s = time.perf_counter() - t0
    S_o = S_all[0]
    P_o = sp.csr_matrix((S_o > cut) if cut == 0.0 else (S_o >= cut))
    repro.append(original_report(name, Yo_te, P_o, fit_s))
    print(repro[-1])
    if Xo_unl is not None:
        S_u = S_all[1]; P_u = (S_u > cut) if cut == 0.0 else (S_u >= cut)
        res = pd.DataFrame({"content": unl["content"],
                            "tags": [",".join(t.replace("_", " ") for t in mlb.classes_[row]) for row in P_u]})
        res.to_csv(OUT / out_name, sep="\t", index=False)
        print(f"  wrote {out_name}: {len(res):,} articles, {P_u.sum(1).mean():.2f} tags per article on average")
        del S_u, P_u
    del S_o, P_o, S_all
repro_df = pd.DataFrame(repro).set_index("model")
repro_df["2024 reported micro_f1"] = [0.2141, 0.3340][: len(repro_df)]
repro_df.to_csv(MET / "original_protocol_reproduction.csv")
repro_df.round(4)

# %% [markdown]
# ### 9.1 The original comparison chart (`solution_compare.ipynb`)
#
# The 2024 chart compared LR, SGD and CNN on samples / micro / macro F1. Here the reported 2024 values are
# shown next to the re-run. The CNN is re-run in `01_gpu_deep_learning.ipynb` (it needs a GPU); its 2024
# numbers were obtained with the threshold tuned on the test split.

# %%
reported_2024 = pd.DataFrame({"samples_f1": [0.2670, 0.1706, 0.3967], "micro_f1": [0.3340, 0.2141, 0.4482],
                              "macro_f1": [0.1910, 0.0845, 0.3623]},
                             index=["Logistic Regression", "SGDClassifier", "CNN (test-tuned threshold)"])
rerun = pd.DataFrame({"samples_f1": repro_df["samples_f1"].values, "micro_f1": repro_df["micro_f1"].values,
                      "macro_f1": repro_df["macro_f1 (all labels)"].values},
                     index=["SGDClassifier", "Logistic Regression"][: len(repro_df)])
fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for ax, (title, tab) in zip(axes, [("2024 reported (solution_compare.ipynb)", reported_2024),
                                   ("re-run of the 2024 code (this notebook)", rerun.loc[[i for i in reported_2024.index if i in rerun.index]])]):
    x = np.arange(len(tab)); w = 0.26
    for j, col in enumerate(["samples_f1", "micro_f1", "macro_f1"]):
        ax.bar(x + (j - 1) * w, tab[col], width=w - 0.02, color=viz.PALETTE[j], label=col.replace("_", " "))
        for xx, v in zip(x + (j - 1) * w, tab[col]):
            ax.text(xx, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=viz.TEXT)
    ax.set_xticks(x); ax.set_xticklabels(tab.index, fontsize=9); ax.set_title(title); ax.grid(axis="x", visible=False)
axes[0].set_ylabel("F1"); axes[0].legend(); axes[0].set_ylim(0, 0.6)
fig.tight_layout(); viz.save(fig, "00d_original_solution_compare", FIG); plt.show()

# %% [markdown]
# # Part B. Data audit: what the original filtering missed
#
# The original pipeline drops only rows where *both* content and tags are identical. Copies of the same
# article with different tag lists, or with whitespace/case differences, survive. We fingerprint the
# cleaned text (lower-case, NFC, canonical tone marks, punctuation removed) and check how many test
# articles in the original split have an identical copy in its training part.

# %%
orig["text"] = orig["content"].map(vtext.clean_text)
orig["fp"] = orig["text"].map(vtext.fingerprint)
fp_train = set(orig.loc[io_tr, "fp"])
leak = orig.loc[io_te, "fp"].isin(fp_train)
grp = orig.groupby("fp")["tags"].agg(["size", "nunique"])
print(f"normalised duplicate groups after original filtering: {(grp['size'] > 1).sum():,} "
      f"({grp.loc[grp['size'] > 1, 'size'].sum():,} articles), of which with conflicting tag lists: "
      f"{((grp['size'] > 1) & (grp['nunique'] > 1)).sum():,}")
print(f"original test articles with an identical copy in the original training split: {leak.sum():,} "
      f"({leak.mean():.2%})")
vc = raw["content"].value_counts()
print("most repeated raw contents:")
for txt, n in vc.head(4).items():
    print(f"  {n:4d} x  {txt[:90]!r}")

# %% [markdown]
# ### Cleaning used from here on
#
# Starting from the original preprocessed articles, each normalised-duplicate group is merged into one
# article whose tags are the union of the copies' tags, and articles shorter than 20 words are dropped.
# The original `preprocessed_content` is carried along unchanged.

# %%
clean, qrep = dataset.prepare(orig[["content", "tags", "preprocessed_content"]], min_words=20,
                              carry=("preprocessed_content",))
qrep.as_frame().to_csv(MET / "data_quality.csv", index=False)
clean["split"] = dataset.split(clean, val_size=0.1, test_size=0.1, seed=SEED)
def _tags_in_text(row):
    padded = f" {row.text} "
    return np.mean([f" {t} " in padded for t in row.tag_list]) if row.tag_list else np.nan
clean["tag_in_text_share"] = [_tags_in_text(r) for r in clean.itertuples()]
print(clean["split"].value_counts().to_string())
qrep.as_frame()

# %% [markdown]
# # Part C. Exploratory data analysis
# ### 10.1 Article length and tags per article

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
nw = clean["n_words"].clip(upper=clean["n_words"].quantile(0.99))
axes[0].hist(nw, bins=60, color=viz.PALETTE[0], edgecolor="white", linewidth=0.5)
med = clean["n_words"].median()
axes[0].axvline(med, color=viz.TEXT, lw=1.2, ls="--")
axes[0].annotate(f"median {med:,.0f} syllables", (med, axes[0].get_ylim()[1] * 0.9), xytext=(8, 0),
                 textcoords="offset points", color=viz.TEXT)
axes[0].set(title="Article length (syllables, clipped at p99)", xlabel="syllables", ylabel="articles")
tc = clean["n_tags"].value_counts().sort_index()
axes[1].bar(tc.index, tc.values, color=viz.PALETTE[0], width=0.8)
axes[1].set_yscale("log")
axes[1].set(title="Tags per article", xlabel="number of tags", ylabel="articles (log scale)")
fig.tight_layout(); viz.save(fig, "01_length_and_tag_count", FIG); plt.show()
print(clean["n_words"].describe(percentiles=[.5, .9, .99]).round(0).to_string())
print(clean["n_tags"].value_counts(normalize=True).head(3).round(4).to_string())

# %% [markdown]
# ### 10.2 The tag long tail and vocabulary coverage
#
# A classifier can only predict tags in its vocabulary, so the coverage curve is the recall ceiling for
# each vocabulary size. Computed on the training split only.

# %%
train_df = clean[clean["split"] == "train"]
freq = lab.tag_frequencies(train_df["tag_list"])
ranked = np.array(sorted(freq.values(), reverse=True))
n_tag_occ = ranked.sum()
sizes = np.unique(np.logspace(1, np.log10(len(ranked)), 40).astype(int))
cov = [ranked[:k].sum() / n_tag_occ for k in sizes]
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].loglog(np.arange(1, len(ranked) + 1), ranked, color=viz.PALETTE[0], lw=2)
axes[0].set(title="Tag frequency by rank (train split)", xlabel="tag rank (log)", ylabel="articles with tag (log)")
axes[1].semilogx(sizes, cov, color=viz.PALETTE[0], lw=2)
k_cov = ranked[:TOP_K_LABELS].sum() / n_tag_occ
axes[1].axvline(TOP_K_LABELS, color=viz.PALETTE[1], lw=1.5, ls="--")
axes[1].annotate(f"top {TOP_K_LABELS:,} tags cover {k_cov:.1%}\nof tag occurrences", (TOP_K_LABELS, k_cov),
                 xytext=(10, -40), textcoords="offset points", color=viz.TEXT)
axes[1].set(title="Share of tag occurrences covered by the top-k tags", xlabel="vocabulary size k (log)",
            ylabel="coverage", ylim=(0, 1))
axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
fig.tight_layout(); viz.save(fig, "02_tag_long_tail", FIG); plt.show()
singletons = sum(1 for v in freq.values() if v == 1)
print(f"distinct tags in train: {len(freq):,} | used once: {singletons:,} ({singletons / len(freq):.1%})")
for k in (1000, 3000, 6704, 10000):
    print(f"top {k:>6,}: covers {ranked[:k].sum() / n_tag_occ:.1%} of tag occurrences")

# %% [markdown]
# ### 10.3 Most frequent tags

# %%
top = pd.Series(freq).sort_values(ascending=False).head(25)
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(top.index[::-1], top.values[::-1], color=viz.PALETTE[0], height=0.7)
for y, v in enumerate(top.values[::-1]):
    ax.text(v, y, f" {v:,}", va="center", color=viz.MUTED, fontsize=8)
ax.set(title="25 most frequent tags (train split)", xlabel="articles"); ax.grid(axis="y", visible=False)
fig.tight_layout(); viz.save(fig, "03_top_tags", FIG); plt.show()

# %% [markdown]
# ### 10.4 Label co-occurrence (P(column tag | row tag), 20 most frequent tags)

# %%
top20 = list(top.index[:20])
Y20 = lab.binarize(list(train_df["tag_list"]), top20)
C = lab.cooccurrence(Y20).astype(float)
cond = C / np.maximum(np.diag(C)[:, None], 1)
np.fill_diagonal(cond, np.nan)
fig, ax = plt.subplots(figsize=(9, 7.5))
im = ax.imshow(cond, cmap=viz.SEQ_CMAP, vmin=0, vmax=np.nanmax(cond))
ax.set_xticks(range(20)); ax.set_xticklabels(top20, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(20)); ax.set_yticklabels(top20, fontsize=8); ax.grid(False)
fig.colorbar(im, ax=ax, label="P(column tag | row tag)", shrink=0.8)
ax.set_title("Co-occurrence of the 20 most frequent tags")
fig.tight_layout(); viz.save(fig, "04_tag_cooccurrence", FIG); plt.show()
pairs = [(top20[i], top20[j], cond[i, j]) for i in range(20) for j in range(20) if i != j]
for a, b, p in sorted(pairs, key=lambda x: -x[2])[:8]:
    print(f"  P({b!r} | {a!r}) = {p:.2f}")

# %% [markdown]
# ### 10.5 How extractive are editor tags?

# %%
present = clean["tag_in_text_share"]
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(present.dropna(), bins=20, color=viz.PALETTE[0], edgecolor="white")
ax.axvline(present.mean(), color=viz.TEXT, ls="--", lw=1.2)
ax.annotate(f"mean {present.mean():.1%}", (present.mean(), ax.get_ylim()[1] * 0.9), xytext=(8, 0),
            textcoords="offset points")
ax.set(title="Share of an article's tags that appear verbatim in its text", xlabel="share", ylabel="articles")
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
fig.tight_layout(); viz.save(fig, "05_tags_in_text", FIG); plt.show()
pairs_in = [f" {t} " in f" {txt} " for txt, tl in zip(clean["text"], clean["tag_list"]) for t in tl]
print(f"tag occurrences found verbatim in their article: {np.mean(pairs_in):.1%}")

# %% [markdown]
# ### 10.6 Vocabulary and n-grams (original segmented text)
#
# Top words and word bigrams of the original `preprocessed_content` (segmented, custom stopwords removed).

# %%
sample_pp = clean["preprocessed_content"].sample(min(20000, len(clean)), random_state=SEED)
def top_ngrams(texts, n, k=20):
    cv = CountVectorizer(ngram_range=(n, n), token_pattern=r"\S+", min_df=5, max_features=200000)
    Xc = cv.fit_transform(texts)
    counts = np.asarray(Xc.sum(axis=0)).ravel(); terms = cv.get_feature_names_out()
    keep = [i for i in np.argsort(-counts) if not any(w.isdigit() or w.replace("_", " ") in STOP_PLAIN
                                                      for w in terms[i].split())]
    return pd.Series(counts[keep[:k]], index=terms[keep[:k]])
uni, bi = top_ngrams(sample_pp, 1), top_ngrams(sample_pp, 2)
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
for ax, s, ttl in [(axes[0], uni, "Top words"), (axes[1], bi, "Top word bigrams")]:
    ax.barh(s.index[::-1], s.values[::-1], color=viz.PALETTE[0], height=0.7)
    ax.set(title=f"{ttl} ({len(sample_pp):,}-article sample)", xlabel="count"); ax.grid(axis="y", visible=False)
fig.tight_layout(); viz.save(fig, "06_top_ngrams", FIG); plt.show()

# %% [markdown]
# ### 10.7 Topic structure: the original K-Means clustering, interpreted
#
# The 2024 notebooks clustered articles with K-Means (k = 6) on a 100k-feature count matrix and found
# one giant cluster ("knowledge mining unsuccessful"). Raw counts favour long articles and frequent
# words; here the same K-Means runs on L2-normalised TF-IDF (cosine geometry), and each cluster is
# described by its top terms and most frequent tags.

# %%
tf_km = TfidfVectorizer(token_pattern=r"\S+", min_df=10, max_df=0.5, max_features=50000, sublinear_tf=True)
X_km = tf_km.fit_transform(sample_pp)
km = KMeans(n_clusters=6, random_state=SEED, n_init=10).fit(X_km)
terms = tf_km.get_feature_names_out()
km_tags = clean.loc[sample_pp.index, "tag_list"]
rows = []
for c in range(6):
    members = km.labels_ == c
    tag_top = Counter(t for tl in km_tags[members] for t in tl).most_common(5)
    rows.append({"cluster": c, "articles": int(members.sum()),
                 "top_terms": ", ".join(terms[i] for i in km.cluster_centers_[c].argsort()[::-1][:8]),
                 "top_tags": ", ".join(t for t, _ in tag_top)})
clusters = pd.DataFrame(rows).sort_values("articles", ascending=False)
clusters.to_csv(MET / "kmeans_clusters.csv", index=False)
sil = silhouette_score(X_km, km.labels_, metric="cosine", sample_size=min(5000, X_km.shape[0]), random_state=SEED)
print(f"cosine silhouette (k=6, sample): {sil:.3f}")
clusters

# %% [markdown]
# # Part D. Fixed protocol and new models
#
# ## 11. Setup
#
# * **Split:** 80/10/10 random split of the de-duplicated articles (seed 42).
# * **Labels:** the 6,704 most frequent tags of the **training split** (frequency >= 2).
# * **Features:** the original `TfidfVectorizer(max_features=100000)` on the original
#   `preprocessed_content`, fitted on training articles only.
# * **Decision rule:** for every model a global threshold and a fixed top-k are tuned on validation
#   micro-F1; the better rule is applied once to test.

# %%
tr, va, te = (clean[clean["split"] == s].reset_index(drop=True) for s in ("train", "val", "test"))
vocab = lab.build_vocab(tr["tag_list"], top_k=TOP_K_LABELS, min_freq=2)
Ytr, Yva, Yte = (lab.binarize(list(d["tag_list"]), vocab) for d in (tr, va, te))
gold_te = np.array([len(t) for t in te["tag_list"]])
cov_tag, cov_doc = lab.coverage(list(te["tag_list"]), vocab)
print(f"train/val/test = {len(tr):,}/{len(va):,}/{len(te):,} | labels = {len(vocab):,}")
print(f"test tags inside vocabulary: {cov_tag:.1%} (recall ceiling) | test articles with >=1 in-vocab tag: {cov_doc:.1%}")
t0 = time.perf_counter()
vec = TfidfVectorizer(max_features=legacy.ORIGINAL_TFIDF_MAX_FEATURES, dtype=np.float32)
Xtr = vec.fit_transform(tr["preprocessed_content"]); Xva = vec.transform(va["preprocessed_content"])
Xte = vec.transform(te["preprocessed_content"])
print(f"TF-IDF: {Xtr.shape[1]:,} features ({time.perf_counter() - t0:.0f}s)")
Xunl = vec.transform(unl["preprocessed_content"]) if unl is not None else None

# %% [markdown]
# ## 12. Model benchmarking
#
# | Model | Origin | Idea |
# |---|---|---|
# | Popularity (dummy) | new | same most frequent tags for every article |
# | SGDClassifier (OvR) | 2024 | linear SVM-style classifier trained by SGD, default settings |
# | Logistic Regression (OvR) | 2024 | per-tag logistic regression, default settings |
# | Multinomial NB (OvR) | new | per-tag generative model |
# | Linear SVM (OvR) | new (listed in the 2024 README, absent from the code) | liblinear max-margin |
# | kNN tag voting | new | tags of the 30 most similar training articles |
# | Lexical match | new | P(tag assigned / tag phrase occurs in text), learned on train |
# | Hybrid | new | blend of kNN + lexical + calibrated Linear SVM, weights tuned on validation |

# %%
results, scores_va, scores_te, timings, fitted = {}, {}, {}, {}, {}
scores_unl, UNL_MODELS = {}, {"Linear SVM"}   # unlabelled course test set: best CPU model only

def run(name, model, fit_args, va_args, te_args):
    t0 = time.perf_counter()
    if isinstance(model, M.OvRLinear):         # train once, score val + test, keep only scores
        extra = [Xunl] if (Xunl is not None and name in UNL_MODELS) else []
        out = model.fit_score(*fit_args, [va_args[0], te_args[0]] + extra)
        scores_va[name], scores_te[name] = out[0], out[1]
        if extra:
            scores_unl[name] = out[2]
        timings[name] = {"fit_s": round(time.perf_counter() - t0, 1), "score_s": 0.0}
    else:
        model.fit(*fit_args); t_fit = time.perf_counter() - t0
        t0 = time.perf_counter(); scores_va[name] = model.score(*va_args); scores_te[name] = model.score(*te_args)
        timings[name] = {"fit_s": round(t_fit, 1), "score_s": round(time.perf_counter() - t0, 1)}
        fitted[name] = model
    print(f"{name:<30} fit+score {sum(timings[name].values()):8.1f}s")

run("Popularity (dummy)", M.PopularityRanker(), (Xtr, Ytr), (Xva,), (Xte,))
run("SGDClassifier", M.OvRLinear(SGDClassifier(random_state=SEED), "SGDClassifier", N_JOBS), (Xtr, Ytr), (Xva,), (Xte,))
run("Logistic Regression", M.OvRLinear(LogisticRegression(), "Logistic Regression", N_JOBS), (Xtr, Ytr), (Xva,), (Xte,))
run("Multinomial NB", M.OvRLinear(MultinomialNB(alpha=0.1), "Multinomial NB", N_JOBS), (Xtr, Ytr), (Xva,), (Xte,))
run("Linear SVM", M.OvRLinear(LinearSVC(C=0.5), "Linear SVM", N_JOBS), (Xtr, Ytr), (Xva,), (Xte,))
run("kNN tag voting", M.KNNTagger(k=30, power=2.0), (Xtr, Ytr), (Xva,), (Xte,))
run("Lexical match", M.LexicalTagger(vocab), (list(tr["text"]), Ytr), (list(va["text"]),), (list(te["text"]),))
lex = fitted["Lexical match"]

# %% [markdown]
# ### Hybrid: blend weights tuned on validation
#
# The first full run blended kNN, lexical and Logistic Regression, because LR outputs probabilities;
# the blend (micro-F1 0.527) lost to Linear SVM alone (0.588). Linear SVM scores are unbounded, so they
# are first mapped to [0, 1] with one Platt sigmoid fitted on validation cells, then blended with kNN
# and lexical scores. Weights are chosen on validation micro-F1.

# %%
cal_svm = M.SigmoidCalibrator(seed=SEED).fit(scores_va["Linear SVM"], Yva)
print(f"SVM sigmoid: a={cal_svm.a_:.3f}, b={cal_svm.b_:.3f}")
svm_va, svm_te = cal_svm.transform(scores_va["Linear SVM"]), cal_svm.transform(scores_te["Linear SVM"])
parts_va = [scores_va["kNN tag voting"], scores_va["Lexical match"], svm_va]
parts_te = [scores_te["kNN tag voting"], scores_te["Lexical match"], svm_te]
grid = [(a, b, round(1 - a - b, 2)) for a in np.arange(0, 1.01, 0.1) for b in np.arange(0, 1.01 - a, 0.1)]
best_w, best_f = None, -1
for w in grid:
    f = ev.tune_topk(M.blend(parts_va, w), Yva, k_max=25)["micro_f1"]
    if f > best_f:
        best_w, best_f = w, f
best_w = tuple(round(float(x), 2) for x in best_w)
print("best blend weights (kNN, lexical, calibrated SVM):", best_w, f"| val micro-F1 {best_f:.4f}")
scores_va["Hybrid"] = M.blend(parts_va, best_w)
scores_te["Hybrid"] = M.blend(parts_te, best_w)
del svm_va, svm_te, parts_va, parts_te
timings["Hybrid"] = {"fit_s": 0.0, "score_s": 0.0}

# %% [markdown]
# ## 13. Model evaluation
#
# `... @2024 decision` rows apply the original `predict()` rule (probability 0.5 for LR, decision
# function 0 for SGD) to the same models, isolating the effect of threshold tuning.

# %%
rows, decisions, preds_te = [], {}, {}
for name in scores_va:
    th = ev.tune_threshold(scores_va[name], Yva)
    tk = ev.tune_topk(scores_va[name], Yva, k_max=25)
    if th["micro_f1"] >= tk["micro_f1"]:
        rule, P = f"threshold={th['threshold']:.4g}", ev.predict_threshold(scores_te[name], th["threshold"])
    else:
        rule, P = f"top-{tk['k']}", ev.predict_topk(scores_te[name], tk["k"])
    decisions[name] = {"rule": rule, "val_micro_f1": round(max(th["micro_f1"], tk["micro_f1"]), 4)}
    preds_te[name] = P
    m = ev.multilabel_metrics(Yte, P, gold_te); m.update(ev.precision_recall_at_k(scores_te[name], Yte, ks=(1, 5, 10)))
    rows.append({"model": name, "decision (tuned on val)": rule, **m, **timings[name]})
for name, t in [("SGDClassifier", 0.0), ("Logistic Regression", 0.5)]:
    P = ev.predict_threshold(scores_te[name], t, min_one=False)
    m = ev.multilabel_metrics(Yte, P, gold_te); m.update(ev.precision_recall_at_k(scores_te[name], Yte, ks=(1, 5, 10)))
    rows.append({"model": f"{name} @2024 decision", "decision (tuned on val)": f"threshold={t} (untuned)", **m, **timings[name]})
bench = pd.DataFrame(rows).set_index("model")
bench.to_csv(MET / "benchmark_test.csv")
for name, S_u in scores_unl.items():   # same decision rule as chosen on validation
    rule = decisions[name]["rule"]
    P_u = ev.predict_topk(S_u, int(rule.split("-")[1])) if rule.startswith("top-") else \
        ev.predict_threshold(S_u, float(rule.split("=")[1]))
    inv_v = np.array(vocab)
    pd.DataFrame({"content": unl["content"], "tags": [",".join(inv_v[P_u[i].indices]) for i in range(P_u.shape[0])]}) \
        .to_csv(OUT / f"{name.replace(' ', '_').lower()}_result.tsv", sep="\t", index=False)
    print(f"wrote predictions of {name} for {P_u.shape[0]:,} unlabelled articles ({rule})")
show_cols = ["decision (tuned on val)", "micro_f1", "macro_f1", "weighted_f1", "samples_f1", "micro_precision",
             "micro_recall", "recall_vs_all_gold", "jaccard_samples", "hamming_loss", "P@5", "avg_pred_tags", "fit_s"]
bench[show_cols].sort_values("micro_f1", ascending=False).round(4)

# %%
order = bench.sort_values("micro_f1")["micro_f1"].index
fig, ax = plt.subplots(figsize=(10, 5.5))
yy = np.arange(len(order)); h = 0.38
ax.barh(yy + h / 2, bench.loc[order, "micro_f1"], height=h, color=viz.PALETTE[0], label="micro-F1")
ax.barh(yy - h / 2, bench.loc[order, "macro_f1"], height=h, color=viz.PALETTE[1], label="macro-F1")
for y, (a, b) in enumerate(zip(bench.loc[order, "micro_f1"], bench.loc[order, "macro_f1"])):
    ax.text(a, y + h / 2, f" {a:.3f}", va="center", fontsize=8, color=viz.TEXT)
    ax.text(b, y - h / 2, f" {b:.3f}", va="center", fontsize=8, color=viz.TEXT)
ax.set_yticks(yy); ax.set_yticklabels(order); ax.grid(axis="y", visible=False)
ax.set(title=f"Test-set F1 by model ({len(vocab):,} labels, {len(te):,} test articles)", xlabel="F1")
ax.legend(loc="lower right")
fig.tight_layout(); viz.save(fig, "07_model_benchmark", FIG); plt.show()

# %% [markdown]
# ### 13.0 How sure are these differences? Bootstrap confidence intervals
#
# One split gives one number per model. Resampling test articles 300 times (the same resamples for every
# model, so differences are paired) gives a 95% interval for micro-F1 and for the gain over the 2024
# Logistic Regression decision rule.

# %%
ref = "Logistic Regression @2024 decision"
preds_all = dict(preds_te)
preds_all[ref] = ev.predict_threshold(scores_te["Logistic Regression"], 0.5, min_one=False)
ci = ev.bootstrap_micro_f1(Yte, preds_all, n_boot=300, seed=SEED, reference=ref)
ci.to_csv(MET / "bootstrap_micro_f1_ci.csv")
ci.sort_values("micro_f1", ascending=False).round(4)

# %% [markdown]
# ### 13.1 Threshold and top-k sensitivity (validation)

# %%
best_name = bench.drop(index=[i for i in bench.index if "@2024" in i])["micro_f1"].idxmax()
curve_models = list(dict.fromkeys(["Logistic Regression", "kNN tag voting", best_name]))
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for i, name in enumerate(curve_models):
    curve = ev.tune_topk(scores_va[name], Yva, k_max=25)["curve"]
    axes[0].plot(range(1, len(curve) + 1), curve, lw=2, color=viz.PALETTE[i], label=name, marker="o", ms=3)
axes[0].set(title="Validation micro-F1 vs tags suggested per article", xlabel="k", ylabel="micro-F1"); axes[0].legend()
S = scores_va["Logistic Regression"]; Yd = Yva.toarray().astype(bool)
ts = np.linspace(0.02, 0.9, 45); f1s, ps, rs = [], [], []
for t in ts:
    Pb = S >= t; tp = (Pb & Yd).sum(); npred = Pb.sum()
    ps.append(tp / max(npred, 1)); rs.append(tp / Yd.sum()); f1s.append(2 * tp / (npred + Yd.sum()))
axes[1].plot(ts, f1s, lw=2, color=viz.PALETTE[0], label="micro-F1")
axes[1].plot(ts, ps, lw=2, color=viz.PALETTE[1], label="precision")
axes[1].plot(ts, rs, lw=2, color=viz.PALETTE[2], label="recall")
axes[1].axvline(0.5, color=viz.MUTED, ls=":", lw=1.2); axes[1].text(0.51, 0.02, "2024 default 0.5", color=viz.MUTED)
tb = ts[int(np.argmax(f1s))]; axes[1].axvline(tb, color=viz.TEXT, ls="--", lw=1.2)
axes[1].text(tb + 0.01, max(f1s) + 0.02, f"best {tb:.2f}", color=viz.TEXT)
axes[1].set(title="Logistic Regression: threshold trade-off (validation)", xlabel="threshold", ylabel="score"); axes[1].legend()
fig.tight_layout(); viz.save(fig, "08_threshold_topk", FIG); plt.show()

# %% [markdown]
# ### 13.2 Ablation: original word segmentation vs syllable n-grams
#
# Does the expensive segmentation step help? Linear SVM is re-trained with the same split, labels and
# **the same 100,000-feature budget**, changing one thing at a time:
#
# 1. the original setting (segmented words, plain TF-IDF);
# 2. segmented words with sublinear tf and `max_df=0.5` (weighting only);
# 3. syllable unigrams + bigrams of the cleaned text, same weighting (no segmenter, no stopword list).
#
# (The first full run compared against 300,000 syllable features, which mixed two changes and took
# 3.8 hours.)

# %%
tfidf_kw = dict(ngram_range=(1, 1), sublinear_tf=True, max_df=0.5, max_features=legacy.ORIGINAL_TFIDF_MAX_FEATURES, dtype=np.float32)
variants = {
    "segmented words, plain TF-IDF (2024)": None,
    "segmented words, sublinear TF-IDF": (TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", **tfidf_kw), "preprocessed_content"),
    "syllable 1-2-grams, sublinear TF-IDF": (TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", min_df=3,
                                             **{**tfidf_kw, "ngram_range": (1, 2)}), "text"),
}
abl_rows = []
for feat, spec in variants.items():
    if spec is None:
        s_va, s_te, fit_s, n_feat = scores_va["Linear SVM"], scores_te["Linear SVM"], timings["Linear SVM"]["fit_s"], Xtr.shape[1]
    else:
        v, col = spec
        A = v.fit_transform(tr[col]); B = v.transform(va[col]); Cm = v.transform(te[col]); n_feat = A.shape[1]
        t0 = time.perf_counter()
        s_va, s_te = M.OvRLinear(LinearSVC(C=0.5), "svm", N_JOBS).fit_score(A, Ytr, [B, Cm])
        fit_s = time.perf_counter() - t0
        del A, B, Cm
    tk = ev.tune_topk(s_va, Yva, k_max=25); th = ev.tune_threshold(s_va, Yva)
    P = ev.predict_topk(s_te, tk["k"]) if tk["micro_f1"] > th["micro_f1"] else ev.predict_threshold(s_te, th["threshold"])
    m = ev.multilabel_metrics(Yte, P, gold_te)
    abl_rows.append({"features": feat, "n_features": n_feat, "micro_f1": m["micro_f1"], "macro_f1": m["macro_f1"],
                     "samples_f1": m["samples_f1"], "fit_s": round(fit_s, 1)})
    print(abl_rows[-1])
ablation = pd.DataFrame(abl_rows).set_index("features"); ablation.to_csv(MET / "ablation_text_representation.csv")
ablation.round(4)

# %% [markdown]
# ### 13.3 Per-label performance by tag frequency

# %%
train_freq = np.asarray(Ytr.sum(axis=0)).ravel()
buckets = pd.cut(train_freq, bins=[0, 25, 50, 100, 250, 1000, np.inf],
                 labels=["2-25", "26-50", "51-100", "101-250", "251-1000", ">1000"])
show_models = [m for m in ["Logistic Regression", "Linear SVM", "kNN tag voting", "Lexical match", "Hybrid"] if m in preds_te]
bucket_f1 = {}
for name in show_models:
    rep = ev.per_label_report(Yte, preds_te[name], vocab, train_freq)
    rep["bucket"] = buckets
    bucket_f1[name] = rep[rep["test_support"] > 0].groupby("bucket", observed=True)["f1"].mean()
best_report = ev.per_label_report(Yte, preds_te[best_name], vocab, train_freq)
best_report = best_report[best_report["test_support"] > 0]
bucket_df = pd.DataFrame(bucket_f1)
bucket_df["labels_in_bucket"] = pd.Series(buckets).value_counts().reindex(bucket_df.index).values
bucket_df.to_csv(MET / "f1_by_frequency_bucket.csv")
fig, ax = plt.subplots(figsize=(10, 4.5))
xb = np.arange(len(bucket_df)); w = 0.8 / len(show_models)
for i, name in enumerate(show_models):
    ax.bar(xb + (i - (len(show_models) - 1) / 2) * w, bucket_df[name], width=w * 0.92, color=viz.PALETTE[i], label=name)
ax.set_xticks(xb); ax.set_xticklabels([f"{b}\n({n:,} labels)" for b, n in zip(bucket_df.index, bucket_df["labels_in_bucket"])])
ax.set(title="Mean per-label test F1 by training frequency", xlabel="training articles per tag", ylabel="mean F1")
ax.legend(ncol=3, fontsize=8); ax.grid(axis="x", visible=False)
fig.tight_layout(); viz.save(fig, "09_f1_by_frequency", FIG); plt.show()
bucket_df.round(3)

# %% [markdown]
# ### 13.4 Multi-label confusion matrices for selected tags (best model)

# %%
best_report.to_csv(MET / f"per_label_{best_name.replace(' ', '_').lower()}.csv", index=False)
pick = (best_report.sort_values("test_support", ascending=False).head(40)
        .sort_values("f1").iloc[[0, 1, 2, -3, -2, -1]])
cols = [vocab.index(t) for t in pick["tag"]]
cms = ev.binary_confusions(Yte, preds_te[best_name], cols)
fig, axes = plt.subplots(1, 6, figsize=(16, 3))
for ax, cm, t in zip(axes, cms, pick["tag"]):
    ax.imshow(cm, cmap=viz.SEQ_CMAP); ax.grid(False)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=8, color="white" if v > cm.max() / 2 else viz.TEXT)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["pred 0", "pred 1"], fontsize=8)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["true 0", "true 1"], fontsize=8)
    ax.set_title(f"{t}\nF1={best_report.set_index('tag').loc[t, 'f1']:.2f}", fontsize=9)
fig.suptitle(f"{best_name}: 3 weakest and 3 strongest of the 40 most frequent test tags", y=1.08)
fig.tight_layout(); viz.save(fig, "10_label_confusions", FIG); plt.show()
pick[["tag", "train_freq", "test_support", "precision", "recall", "f1"]].round(3)

# %% [markdown]
# # Part E. Error analysis
# ### 14.1 Most frequent false positives and false negatives (best model)

# %%
fp = best_report.sort_values("fp", ascending=False).head(12)[["tag", "fp", "precision", "test_support"]]
fn = best_report.sort_values("fn", ascending=False).head(12)[["tag", "fn", "recall", "test_support"]]
lex_prec = pd.Series(lex.precision_, index=vocab)
fp["P(assigned|in text)"] = fp["tag"].map(lex_prec).values
fn["P(assigned|in text)"] = fn["tag"].map(lex_prec).values
print("Most frequent false positives"); print(fp.round(3).reset_index(drop=True).to_string())
print("\nMost frequent false negatives"); print(fn.round(3).reset_index(drop=True).to_string())

# %% [markdown]
# ### 14.2 Per-article F1 by length and by how extractive the tags are

# %%
doc_f1 = ev.per_doc_f1(Yte, preds_te[best_name])
te_an = te.assign(doc_f1=doc_f1)
te_an["length_bucket"] = pd.qcut(te_an["n_words"], 5, labels=["shortest", "short", "medium", "long", "longest"])
te_an["extractive_bucket"] = pd.cut(te_an["tag_in_text_share"], [-0.01, 0.25, 0.5, 0.75, 1.0],
                                    labels=["0-25%", "25-50%", "50-75%", "75-100%"])
by_len = te_an.groupby("length_bucket", observed=True)["doc_f1"].agg(["mean", "count"])
by_ext = te_an.groupby("extractive_bucket", observed=True)["doc_f1"].agg(["mean", "count"])
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].bar(by_len.index.astype(str), by_len["mean"], color=viz.PALETTE[0], width=0.7)
axes[0].set(title="Per-article F1 by length quintile", ylabel="mean article F1")
axes[1].bar(by_ext.index.astype(str), by_ext["mean"], color=viz.PALETTE[0], width=0.7)
axes[1].set(title="Per-article F1 by share of tags found in text", xlabel="tags appearing verbatim", ylabel="mean article F1")
for ax, d in ((axes[0], by_len), (axes[1], by_ext)):
    ax.grid(axis="x", visible=False)
    for x, (v, n) in enumerate(zip(d["mean"], d["count"])):
        ax.text(x, v, f"{v:.3f}\nn={n:,}", ha="center", va="bottom", fontsize=8)
fig.tight_layout(); viz.save(fig, "11_error_by_length_extractiveness", FIG); plt.show()
print(by_len.round(3).to_string()); print(by_ext.round(3).to_string())

# %% [markdown]
# ### 14.3 Worst-predicted articles (qualitative)

# %%
inv = np.array(vocab); vocab_set = set(vocab)
worst = te_an.sort_values(["doc_f1", "n_words"], ascending=[True, False]).head(4)
for i, r in worst.iterrows():
    pred = inv[preds_te[best_name][i].indices]
    gold_in = [t for t in r.tag_list if t in vocab_set]
    print(f"--- test article {i} | F1={r.doc_f1:.2f} | {r.n_words} syllables | {len(r.tag_list)} gold tags, {len(gold_in)} in vocabulary")
    print("text     :", r.content[:220].replace("\n", " "), "...")
    print("gold     :", ", ".join(r.tag_list[:12]))
    print("predicted:", ", ".join(pred[:12]))

# %% [markdown]
# ### 14.3b What an editor would see: ranked tag suggestions
#
# Top-10 suggestions of the best model for three random test articles, with its score; `✓` marks tags
# the editor actually assigned.

# %%
rng_demo = np.random.default_rng(SEED)
for i in rng_demo.choice(len(te), size=min(3, len(te)), replace=False):
    gold = set(te.loc[i, "tag_list"]); s_row = scores_te[best_name][i]
    top = np.argsort(-s_row)[:10]
    print(f"--- test article {i}: {te.loc[i, 'content'][:160].strip()} ...")
    print("    suggestions:", ", ".join(f"{inv[j]}{' ✓' if inv[j] in gold else ''} ({s_row[j]:.2f})" for j in top))
    print("    editor tags:", ", ".join(list(gold)[:12]))

# %% [markdown]
# ### 14.4 Leakage check: near-duplicates between test and train
#
# After merging exact normalised duplicates, re-published stories with small edits can remain. For every
# test article we take the cosine similarity to its nearest training article and compare F1 with and
# without a near-duplicate (cosine >= 0.9).

# %%
knn1 = M.KNNTagger(k=1).fit(Xtr, Ytr)
te_an["nn_sim"] = np.concatenate([s.ravel() for _, _, s in knn1.neighbors(Xte)])
near = (te_an["nn_sim"] >= 0.9).values
print(f"test articles with a train near-duplicate (cos>=0.9): {near.sum():,} ({near.mean():.1%})")
print(f"mean article F1 with near-dup: {te_an.loc[near, 'doc_f1'].mean():.3f} | without: {te_an.loc[~near, 'doc_f1'].mean():.3f}")
if (~near).any():
    m_nodup = ev.multilabel_metrics(Yte[np.where(~near)[0]], preds_te[best_name][np.where(~near)[0]])
else:  # only possible on tiny synthetic smoke-test data
    m_nodup = {"micro_f1": float("nan")}
print(f"{best_name} micro-F1 on test articles WITHOUT a near-duplicate: {m_nodup['micro_f1']:.4f}")

# %%
summary = {
    "run": {"fast_mode": FAST_MODE, "seed": SEED, "segmenter": SEG_NAME, "segmentation_minutes": round(seg_time / 60, 1),
            "sklearn": __import__("sklearn").__version__},
    "original_protocol_reproduction": repro_df.round(4).reset_index().to_dict(orient="records"),
    "original_split_test_rows_with_train_copy": int(leak.sum()),
    "data": {"raw_rows": int(len(raw)), "after_original_filters": int(len(orig)), "after_dedup_merge": int(len(clean)),
             "train": len(tr), "val": len(va), "test": len(te), "labels": len(vocab), "tfidf_features": int(Xtr.shape[1]),
             "test_tag_coverage": round(cov_tag, 4), "mean_tag_in_text_share": round(float(present.mean()), 4)},
    "decisions": decisions, "hybrid_weights_knn_lex_svm": best_w, "best_model": best_name,
    "near_duplicate_share_test": round(float(near.mean()), 4), "best_micro_f1_without_near_dups": round(m_nodup["micro_f1"], 4),
    "ablation": ablation.round(4).reset_index().to_dict(orient="records"),
    "bootstrap_micro_f1_ci": ci.round(4).reset_index().to_dict(orient="records"),
    "test_metrics": bench[show_cols].round(4).reset_index().to_dict(orient="records"),
}
(MET / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: summary[k] for k in ("decisions", "best_model", "hybrid_weights_knn_lex_svm")}, ensure_ascii=False, indent=1))

# %% [markdown]
# ## 15. Key findings
#
# Numbers below are from the full CPU run (Kaggle Version 2, 16 Dec 2026); the tables above in this
# notebook are the source of truth for the current version.
#
# 1. **The 2024 code is reproducible.** Re-running it gives micro-F1 0.218 (SGD) and 0.335 (LR) against
#    0.214 and 0.334 reported.
# 2. **The decision rule held the 2024 models back.** `predict()` keeps 1.4-2.6 tags per article
#    (precision 0.81-0.90, recall 0.12-0.20). A threshold tuned on validation lifts SGD from 0.218 to 0.556.
# 3. **Linear SVM on the original preprocessing is the best single model**: micro-F1 0.588, macro-F1 0.519,
#    P@1 0.90, and the best F1 in every tag-frequency bucket.
# 4. **Tags are mostly extractive (86 %)** but phrase matching alone reaches only 0.425: many matching
#    phrases are not tagged, and generic tags ("năm", "tp hcm") cause most false positives.
# 5. **Leakage through exact duplicates was small** (26 test articles, 0.27 %); near-duplicates are more
#    common (15 % of test) and lower the best score only from 0.588 to 0.565 when removed.
#
# ## 16. Recommendations
#
# * Serve tags as a **ranked suggestion list** that editors confirm; the first suggestions are reliable,
#   the full set needs review.
# * Always choose thresholds / top-k on held-out data; it mattered more than the model class.
# * Normalise tags (synonyms, abbreviations) and stop-list generic tags before training.
# * Add keyphrase extraction or a larger vocabulary: about half of the editors' tags fall outside the
#   6,704 most frequent ones.
#
# ## 17. Limitations
#
# * Tags are free-text editor keywords, not a curated taxonomy; near-synonyms count as different labels,
#   so some "errors" are acceptable suggestions.
# * Only the 6,704 most frequent tags are modelled; recall against all gold tags is bounded by the
#   coverage printed in section 11.
# * One random split, no confidence intervals: differences of a few thousandths of F1 are not meaningful.
# * VnCoreNLP (the team's first-choice segmenter) needs Java and was replaced by its underthesea fallback,
#   so preprocessed text is close to, not identical with, the 2024 CSVs.
# * The course test file is unlabelled; results are not comparable to the 2024 class leaderboard.
# * No publication dates, so no time-based split; in production new tags appear continuously.
#
# ## 18. Future improvements
#
# * Run the GPU notebook (TextCNN with the 2024 architecture, PhoBERT) under this protocol.
# * Canonicalise tags (synonyms, abbreviations) before training.
# * Keyphrase extraction to recover tags outside the vocabulary.
# * Per-label thresholds for frequent tags; calibrated blending.
#
# ## 19. References
#
# * Original team notebooks in `model/` of this repository (Dec 2024).
# * Tsoumakas & Katakis (2007), *Multi-label classification: an overview*.
# * Bhatia et al., *The Extreme Classification Repository* (P@k evaluation).
# * Kim (2014), *Convolutional Neural Networks for Sentence Classification*.
# * Nguyen & Nguyen (2020), *PhoBERT: Pre-trained language models for Vietnamese*.
# * Vu et al. (2018), *VnCoreNLP*; underthesea Vietnamese NLP toolkit.
