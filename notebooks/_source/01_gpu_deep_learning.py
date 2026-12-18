# %% [markdown]
# # GPU notebook: the 2024 CNN experiments, re-run in full, then under the fixed protocol
#
# **Original project (Dec 2024):** Phung Khoi Nguyen, Nguyen Duc Manh, Nguyen Duc Huy. **This notebook
# (Dec 2026):** re-runs the team's two CNN notebooks exactly, then re-evaluates the same architecture with
# the leakage-controlled protocol of `00_complete_analysis.ipynb`. Needs a Kaggle GPU (T4 or P100) and
# internet (to install underthesea). Runs with *Run All*.
#
# | Part | What it does | Source in the original repo |
# |---|---|---|
# | A. CNN ver1, re-run | all filtered articles, 6,704 tags, `train_test_split(test_size=0.1, random_state=42)`, Keras `Tokenizer`, padding to the longest article, TextCNN, 30 epochs with the **test** split as `validation_data`, threshold sweep 0.05-0.45 **on test**, predictions for the unlabelled course test set at threshold 0.15 | `sol_with_cnn_ver1.ipynb` |
# | B. CNN ver2, re-run | K-Means (k = 6) on `CountVectorizer(max_features=100000)`, 75 % sample stratified by cluster, 10,214 tags, same model and evaluation | `sol-with-cnn-ver2.ipynb` |
# | C. 2024 comparison chart | reported vs re-run, CNN ver1 vs ver2 | `solution_compare.ipynb` |
# | D. Same CNN, fixed protocol | de-duplicated 80/10/10 split, train-only 6,704-tag vocabulary, early stopping and threshold / top-k chosen on **validation**, test scored once | new |
# | E. PhoBERT (optional, off by default) | `vinai/phobert-base-v2` with a sigmoid head on the fixed protocol | new |
#
# Two technical changes were unavoidable and do not change the method: Keras 3 removed
# `keras.preprocessing.text.Tokenizer` and `pad_sequences`, so exact ports are used
# (`vnnews.legacy.KerasLikeTokenizer`, `vnnews.legacy.pad_sequences`); and prediction on the unlabelled set
# is batched instead of one `predict` call per article (same outputs, minutes instead of hours).

# %%
import os, sys, time, json, random, subprocess, importlib, warnings
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp

FAST_MODE = os.environ.get("VNNEWS_FAST", "0") == "1"
SEED = 42
EPOCHS_ORIGINAL = 2 if FAST_MODE else 30   # the 2024 notebooks trained for 30 epochs
EPOCHS_FIXED_MAX = 2 if FAST_MODE else 30  # with early stopping on validation
RUN_PART_A, RUN_PART_B, RUN_PART_D = True, True, True
RUN_PHOBERT = False
N_JOBS = os.cpu_count() or 4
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
        sys.path.insert(0, str(cand)); break

# %%
# __EMBED_VNNEWS__

# %%
import matplotlib.pyplot as plt
from collections import Counter
from sklearn import metrics
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer

import vnnews
from vnnews import data_loader, dataset, labels as lab, evaluation as ev, legacy, viz

random.seed(SEED); np.random.seed(SEED)
viz.set_style()
OUT = data_loader.output_dir()
FIG = OUT / "figures"; FIG.mkdir(exist_ok=True)
MET = OUT / "metrics"; MET.mkdir(exist_ok=True)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
keras.utils.set_random_seed(SEED)
print("TensorFlow", tf.__version__, "| GPUs:", tf.config.list_physical_devices("GPU"), "| FAST_MODE =", FAST_MODE)

# %% [markdown]
# ## 1. Data and the original preprocessing
#
# Identical to Part A of `00_complete_analysis.ipynb`: drop exact duplicates and single-sentence articles,
# original regex, underthesea word segmentation, the team's custom stopwords, lower-case; tags with
# spaces turned into `_`.

# %%
train_path = data_loader.find_training_file()
test_path = data_loader.find_file(data_loader.TEST_FILE)
print("train file:", train_path, "| test file:", test_path)
raw = data_loader.read_articles(train_path)
if FAST_MODE:
    raw = raw.sample(min(4000, len(raw)), random_state=SEED).reset_index(drop=True)
pkg_dir = str(Path(legacy.__file__).parent)
sw = legacy.load_original_stopwords(data_loader.find_file(
    "vietnamese-stopwords-dash-custom.txt", roots=("vietnamese-stopwords", "../vietnamese-stopwords", pkg_dir, "/kaggle/input")))
orig = raw.drop_duplicates(keep="first")
orig = orig[orig["content"].map(legacy.is_paragraph)].reset_index(drop=True)
t0 = time.perf_counter()
orig["preprocessed_content"] = legacy.preprocess_many(orig["content"], sw, n_jobs=N_JOBS, prefer=SEG_PREFER)
orig["preprocessed_tags"] = orig["tags"].map(legacy.preprocess_tags)
print(f"{len(orig):,} articles after the original filters | preprocessing {(time.perf_counter() - t0) / 60:.1f} min")
unl = None
if test_path is not None:
    unl = data_loader.read_articles(test_path)
    if FAST_MODE:
        unl = unl.head(300).reset_index(drop=True)
    unl["preprocessed_content"] = legacy.preprocess_many(unl["content"].fillna(""), sw, n_jobs=N_JOBS, prefer=SEG_PREFER)
    print(f"unlabelled course test set: {len(unl):,} articles")

# %% [markdown]
# ## 2. The 2024 CNN code path
#
# One function reproduces both team notebooks: tags filtered to the `n_tags` most common preprocessed tags
# (counted on the whole dataset), `MultiLabelBinarizer`, `train_test_split(test_size=0.1, random_state=42)`,
# `Tokenizer(lower=True)` fitted on the training texts, post-padding to the word count of the longest
# article, and the TextCNN below, trained for 30 epochs with the test split as validation data. The
# threshold is then swept from 0.05 to 0.45 on the test split, exactly as in 2024.

# %%
def build_textcnn(vocab_size, maxlen, n_labels):
    """The 2024 architecture (sol_with_cnn_ver1.ipynb), layer for layer."""
    model = keras.Sequential([
        layers.Input(shape=(maxlen,)),
        layers.Embedding(vocab_size, 50),
        layers.Dropout(0.2),
        layers.Conv1D(256, 3, padding="valid", activation="relu", strides=1),
        layers.GlobalMaxPooling1D(),
        layers.Dense(256),
        layers.Dropout(0.2),
        layers.Activation("relu"),
        layers.Dense(n_labels),
        layers.Activation("sigmoid"),
    ])
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def count_words(text):
    return len(text.split()) if isinstance(text, str) else 0


def sweep_report(name, Y_true, S, thresholds=np.arange(0.05, 0.5, 0.05)):
    rows = []
    for t in thresholds:
        P = (S >= t).astype(np.int8)
        rows.append({"run": name, "threshold": round(float(t), 2),
                     "subset_accuracy": metrics.accuracy_score(Y_true, P),
                     "samples_f1": metrics.f1_score(Y_true, P, average="samples", zero_division=0),
                     "micro_f1": metrics.f1_score(Y_true, P, average="micro", zero_division=0),
                     "macro_f1": metrics.f1_score(Y_true, P, average="macro", zero_division=0),
                     "hamming_loss": metrics.hamming_loss(Y_true, P)})
    return pd.DataFrame(rows)


def run_original_cnn(name, df_all, df_train, n_tags, epochs):
    all_tags = [t for tags in df_all["preprocessed_tags"].str.split(",") for t in tags]
    common = set(t for t, _ in Counter(all_tags).most_common(n_tags))
    filtered = df_train["preprocessed_tags"].str.split(",").map(lambda ts: [t for t in ts if t in common])
    mlb = MultiLabelBinarizer(); y = mlb.fit_transform(filtered).astype(np.uint8)
    X = df_train["preprocessed_content"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)
    maxlen = int(df_train["preprocessed_content"].apply(count_words).max())
    tok = legacy.KerasLikeTokenizer(lower=True).fit_on_texts(X_train)
    Xtr = legacy.pad_sequences(tok.texts_to_sequences(X_train), maxlen=maxlen)
    Xte = legacy.pad_sequences(tok.texts_to_sequences(X_test), maxlen=maxlen)
    print(f"[{name}] articles {len(df_train):,} | labels {y.shape[1]:,} | train/test {len(Xtr):,}/{len(Xte):,} | "
          f"maxlen {maxlen:,} | vocabulary {len(tok.word_index):,}")
    model = build_textcnn(len(tok.word_index) + 1, maxlen, y.shape[1])
    t0 = time.perf_counter()
    hist = model.fit(Xtr, y_train, batch_size=32, epochs=epochs, validation_data=(Xte, y_test), verbose=2)
    fit_min = (time.perf_counter() - t0) / 60
    S = model.predict(Xte, batch_size=256, verbose=0)
    sweep = sweep_report(name, y_test, S)
    sweep["fit_min"] = round(fit_min, 1)
    return dict(model=model, tok=tok, mlb=mlb, maxlen=maxlen, sweep=sweep, history=hist.history)


def predict_unlabelled(res, out_name, threshold=0.15):
    """2024 prediction step: threshold 0.15, tags joined with ',' and '_' turned back into spaces."""
    if unl is None:
        return
    Xu = legacy.pad_sequences(res["tok"].texts_to_sequences(unl["preprocessed_content"]), maxlen=res["maxlen"])
    S = res["model"].predict(Xu, batch_size=256, verbose=0)
    tags = [",".join(t.replace("_", " ") for t in res["mlb"].classes_[row >= threshold]) for row in S]
    pd.DataFrame({"content": unl["content"], "tags": tags}).to_csv(OUT / out_name, sep="\t", index=False)
    print(f"wrote {out_name}: {len(tags):,} articles, {np.mean([len(t.split(',')) if t else 0 for t in tags]):.1f} tags on average")

# %% [markdown]
# ## Part A. CNN ver1 re-run (`sol_with_cnn_ver1.ipynb`)
#
# 2024 reported best: micro-F1 0.448, samples-F1 0.397, macro-F1 0.362 (threshold chosen on the test split).

# %%
REPORTED = {"CNN ver1": {"micro_f1": 0.4482, "samples_f1": 0.3967, "macro_f1": 0.3623},
            "CNN ver2": {"micro_f1": 0.4232, "samples_f1": 0.3686, "macro_f1": 0.2998}}
sweeps, best_rows = [], []
if RUN_PART_A:
    v1 = run_original_cnn("CNN ver1", orig, orig, 6704, EPOCHS_ORIGINAL)
    sweeps.append(v1["sweep"])
    b = v1["sweep"].sort_values("micro_f1", ascending=False).iloc[0]
    best_rows.append({**b.to_dict(), **{f"2024 reported {k}": v for k, v in REPORTED["CNN ver1"].items()}})
    print(v1["sweep"].round(4).to_string(index=False))
    v1["model"].save(OUT / "cnn_model_ver1.keras")
    predict_unlabelled(v1, "cnn_result.tsv")
    del v1

# %% [markdown]
# ## Part B. CNN ver2 re-run (`sol-with-cnn-ver2.ipynb`)
#
# The second notebook clusters articles with K-Means (k = 6, `CountVectorizer(max_features=100000)`), keeps
# a 75 % sample stratified by cluster and uses 10,214 tags. 2024 reported best: micro-F1 0.423.

# %%
if RUN_PART_B:
    cv2 = CountVectorizer(max_features=100000)
    Xk = cv2.fit_transform(orig["preprocessed_content"])
    orig["cluster_v2"] = KMeans(n_clusters=6, random_state=42, n_init=10).fit_predict(Xk)
    print("cluster sizes:", orig["cluster_v2"].value_counts().to_dict())
    sample_v2 = legacy.stratified_cluster_sample(orig, "cluster_v2", frac=0.75, seed=42)
    v2 = run_original_cnn("CNN ver2", orig, sample_v2, 10214, EPOCHS_ORIGINAL)
    sweeps.append(v2["sweep"])
    b = v2["sweep"].sort_values("micro_f1", ascending=False).iloc[0]
    best_rows.append({**b.to_dict(), **{f"2024 reported {k}": v for k, v in REPORTED["CNN ver2"].items()}})
    print(v2["sweep"].round(4).to_string(index=False))
    del v2, Xk

# %%
if sweeps:
    pd.concat(sweeps).to_csv(MET / "cnn_original_threshold_sweep.csv", index=False)
    cnn_repro = pd.DataFrame(best_rows).set_index("run")
    cnn_repro.to_csv(MET / "cnn_original_reproduction.csv")
    display(cnn_repro.round(4))

# %% [markdown]
# ## Part C. The 2024 comparison chart (`solution_compare.ipynb`), reported vs re-run

# %%
if best_rows:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    runs = [r["run"] for r in best_rows]
    for ax, (title, getter) in zip(axes, [("2024 reported", lambda r, m: REPORTED[r["run"]][m]),
                                          ("re-run (threshold chosen on test, as in 2024)", lambda r, m: r[m])]):
        x = np.arange(len(runs)); w = 0.26
        for j, m in enumerate(["samples_f1", "micro_f1", "macro_f1"]):
            vals = [getter(r, m) for r in best_rows]
            ax.bar(x + (j - 1) * w, vals, width=w - 0.02, color=viz.PALETTE[j], label=m.replace("_", " "))
            for xx, v in zip(x + (j - 1) * w, vals):
                ax.text(xx, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=viz.TEXT)
        ax.set_xticks(x); ax.set_xticklabels(runs); ax.set_title(title); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("F1 on the 10% split"); axes[0].legend(); axes[0].set_ylim(0, 0.6)
    fig.tight_layout(); viz.save(fig, "gpu_00_cnn_original_compare", FIG); plt.show()

# %% [markdown]
# ## Part D. The same CNN under the fixed protocol
#
# Same preprocessed text, same architecture and maximum length. Changed: duplicates merged before an
# 80/10/10 split (seed 42), the 6,704-tag vocabulary and the tokenizer use the training split only, early
# stopping (patience 2) and the decision rule (global threshold or top-k) use the validation split, and the
# test split is scored once. This makes the CNN directly comparable with the CPU benchmark.

# %%
if RUN_PART_D:
    clean, _ = dataset.prepare(orig[["content", "tags", "preprocessed_content"]], min_words=20, carry=("preprocessed_content",))
    clean["split"] = dataset.split(clean, seed=SEED)
    tr, va, te = (clean[clean["split"] == s].reset_index(drop=True) for s in ("train", "val", "test"))
    vocab = lab.build_vocab(tr["tag_list"], top_k=500 if FAST_MODE else 6704, min_freq=2)
    Ytr, Yva, Yte = (lab.binarize(list(d["tag_list"]), vocab) for d in (tr, va, te))
    gold_te = np.array([len(t) for t in te["tag_list"]])
    maxlen = int(orig["preprocessed_content"].apply(count_words).max())
    tok = legacy.KerasLikeTokenizer(lower=True).fit_on_texts(tr["preprocessed_content"])
    Xtr_c, Xva_c, Xte_c = (legacy.pad_sequences(tok.texts_to_sequences(d["preprocessed_content"]), maxlen=maxlen) for d in (tr, va, te))
    print(f"train/val/test {len(tr):,}/{len(va):,}/{len(te):,} | labels {len(vocab):,} | maxlen {maxlen:,}")
    cnn = build_textcnn(len(tok.word_index) + 1, maxlen, len(vocab))
    es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    t0 = time.perf_counter()
    hist = cnn.fit(Xtr_c, Ytr.toarray().astype(np.uint8), batch_size=32, epochs=EPOCHS_FIXED_MAX,
                   validation_data=(Xva_c, Yva.toarray().astype(np.uint8)), callbacks=[es], verbose=2)
    fit_min = (time.perf_counter() - t0) / 60
    S_va = cnn.predict(Xva_c, batch_size=256, verbose=0); S_te = cnn.predict(Xte_c, batch_size=256, verbose=0)
    th = ev.tune_threshold(S_va, Yva); tk = ev.tune_topk(S_va, Yva, k_max=25)
    if th["micro_f1"] >= tk["micro_f1"]:
        rule, P = f"threshold={th['threshold']:.4g}", ev.predict_threshold(S_te, th["threshold"])
    else:
        rule, P = f"top-{tk['k']}", ev.predict_topk(S_te, tk["k"])
    m = ev.multilabel_metrics(Yte, P, gold_te); m.update(ev.precision_recall_at_k(S_te, Yte, ks=(1, 5, 10)))
    gpu_bench = pd.DataFrame([{"model": "TextCNN (2024 architecture)", "decision (tuned on val)": rule,
                               "epochs_run": len(hist.history["loss"]), "fit_min": round(fit_min, 1), **m}]).set_index("model")
    gpu_bench.to_csv(MET / "benchmark_gpu_test.csv")
    ci = ev.bootstrap_micro_f1(Yte, {"TextCNN (2024 architecture)": P}, n_boot=300, seed=SEED)
    ci.to_csv(MET / "bootstrap_micro_f1_ci_gpu.csv")
    display(gpu_bench[["decision (tuned on val)", "micro_f1", "macro_f1", "samples_f1", "micro_precision",
                       "micro_recall", "P@1", "P@5", "epochs_run", "fit_min"]].round(4))
    display(ci.round(4))

# %% [markdown]
# ## Part E. PhoBERT (optional, off by default)
#
# Set `RUN_PHOBERT = True` on a GPU session with internet. It is not part of the reported results.

# %%
if RUN_PHOBERT and RUN_PART_D:
    import torch, torch.nn as nn, torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModel
    torch.manual_seed(SEED)
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    btok = AutoTokenizer.from_pretrained("vinai/phobert-base-v2")
    enc = lambda texts: btok(list(texts), truncation=True, max_length=256, padding="max_length", return_tensors="pt")
    Etr, Eva, Ete = enc(tr["preprocessed_content"]), enc(va["preprocessed_content"]), enc(te["preprocessed_content"])

    class PhoBERTTagger(nn.Module):
        def __init__(self, n_labels):
            super().__init__()
            self.bert = AutoModel.from_pretrained("vinai/phobert-base-v2")
            self.head = nn.Linear(self.bert.config.hidden_size, n_labels)

        def forward(self, ids, mask):
            return self.head(self.bert(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0])

    bert = PhoBERTTagger(len(vocab)).to(DEVICE)
    opt = torch.optim.AdamW([{"params": bert.bert.parameters(), "lr": 3e-5}, {"params": bert.head.parameters(), "lr": 1e-3}])
    Ytr_t = torch.from_numpy(Ytr.toarray().astype(np.float32))

    def bert_predict(E, bs=64):
        bert.eval(); outs = []
        with torch.no_grad():
            for i in range(0, len(E["input_ids"]), bs):
                lo = bert(E["input_ids"][i:i + bs].to(DEVICE), E["attention_mask"][i:i + bs].to(DEVICE))
                outs.append(torch.sigmoid(lo).float().cpu().numpy())
        return np.vstack(outs)

    for epoch in range(3):
        bert.train(); perm = torch.randperm(len(Ytr_t))
        for i in range(0, len(perm), 32):
            idx = perm[i:i + 32]
            lo = bert(Etr["input_ids"][idx].to(DEVICE), Etr["attention_mask"][idx].to(DEVICE))
            loss = F.binary_cross_entropy_with_logits(lo, Ytr_t[idx].to(DEVICE))
            opt.zero_grad(); loss.backward(); opt.step()
    S_va_b, S_te_b = bert_predict(Eva), bert_predict(Ete)
    th = ev.tune_threshold(S_va_b, Yva)
    print(ev.multilabel_metrics(Yte, ev.predict_threshold(S_te_b, th["threshold"]), gold_te))
