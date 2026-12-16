# %% [markdown]
# # Optional GPU experiments: TextCNN and PhoBERT for Vietnamese tag prediction
#
# **Status: NOT EXECUTED by the author.** This notebook is provided as a ready-to-run experiment for a
# Kaggle GPU (T4 / P100). It reuses exactly the same cleaning, de-duplication, split, label vocabulary and
# validation-tuned decision rule as `00_complete_analysis.ipynb`, so its test metrics are directly
# comparable with the CPU benchmark. No result from this notebook is quoted in the README or CV until it
# has been run.
#
# * **TextCNN**: the 2024 team model (`sol_with_cnn_ver1.ipynb`, Keras) with the same architecture, but a
#   proper validation split for early stopping and threshold tuning (the 2024 notebook tuned on its test split).
# * **PhoBERT-base** (`vinai/phobert-base-v2`) fine-tuned with a sigmoid multi-label head. Needs internet
#   to download weights; PhoBERT expects word-segmented input, so `USE_SEGMENTATION` installs `pyvi`.

# %%
import os, sys, time, json, random
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
import time

SEED = 42
TOP_K_LABELS = 6704
RUN_TEXTCNN = True
RUN_PHOBERT = False          # set True on a GPU session with internet enabled
USE_SEGMENTATION = True      # PhoBERT only
MAX_LEN_CNN, MAX_LEN_BERT = 1000, 256
EPOCHS_CNN, EPOCHS_BERT = 30, 3

for cand in [Path.cwd() / "src", Path.cwd().parent / "src", Path("/kaggle/working/src")]:
    if (cand / "vnnews").exists():
        sys.path.insert(0, str(cand)); break

# %%
# __EMBED_VNNEWS__

# %%
import subprocess, importlib
if importlib.util.find_spec("underthesea") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "underthesea"])
from vnnews import data_loader, dataset, labels as lab, evaluation as ev, legacy

random.seed(SEED); np.random.seed(SEED)
OUT = data_loader.output_dir()
N_JOBS = os.cpu_count() or 4

# Same data path as 00_complete_analysis: original filters + original preprocessing, then de-duplicated split
raw = data_loader.read_articles(data_loader.find_training_file())
orig = raw.drop_duplicates(keep="first")
orig = orig[orig["content"].map(legacy.is_paragraph)].reset_index(drop=True)
sw = legacy.load_original_stopwords(data_loader.find_file(
    "vietnamese-stopwords-dash-custom.txt", roots=("vietnamese-stopwords", "../vietnamese-stopwords",
                                                   str(Path(legacy.__file__).parent), "/kaggle/input")))
orig["preprocessed_content"] = legacy.preprocess_many(orig["content"], sw, n_jobs=N_JOBS)
clean, _ = dataset.prepare(orig[["content", "tags", "preprocessed_content"]], min_words=20, carry=("preprocessed_content",))
clean["split"] = dataset.split(clean, seed=SEED)
tr, va, te = (clean[clean["split"] == s].reset_index(drop=True) for s in ("train", "val", "test"))
vocab = lab.build_vocab(tr["tag_list"], top_k=TOP_K_LABELS, min_freq=2)
Ytr, Yva, Yte = (lab.binarize(list(d["tag_list"]), vocab) for d in (tr, va, te))
gold_te = np.array([len(t) for t in te["tag_list"]])
print(len(tr), len(va), len(te), len(vocab))

# %%
def evaluate(name, S_va, S_te):
    th = ev.tune_threshold(S_va, Yva); tk = ev.tune_topk(S_va, Yva, k_max=25)
    if th["micro_f1"] >= tk["micro_f1"]:
        rule, P = f"threshold={th['threshold']:.4g}", ev.predict_threshold(S_te, th["threshold"])
    else:
        rule, P = f"top-{tk['k']}", ev.predict_topk(S_te, tk["k"])
    m = ev.multilabel_metrics(Yte, P, gold_te); m.update(ev.precision_recall_at_k(S_te, Yte, ks=(1, 5, 10)))
    return {"model": name, "rule (tuned on val)": rule, **m}

results = []

# %% [markdown]
# ## TextCNN: the 2024 architecture (`sol_with_cnn_ver1.ipynb`) under the fixed protocol
#
# Same Keras layers as the team notebook: `Embedding(vocab, 50)` -> `Dropout(0.2)` ->
# `Conv1D(256, 3, relu)` -> `GlobalMaxPooling1D` -> `Dense(256)` -> `Dropout(0.2)` -> `ReLU` ->
# `Dense(n_labels, sigmoid)`, binary cross-entropy, Adam, batch 32. Changes, all to fix evaluation:
# the tokenizer and early stopping use train/validation only (the 2024 notebook used its test split as
# `validation_data` and tuned the threshold on it), sequences are capped at `MAX_LEN_CNN` instead of the
# longest article (8,185 tokens), and prediction is batched.

# %%
if RUN_TEXTCNN:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    tf.random.set_seed(SEED)
    tok = keras.preprocessing.text.Tokenizer(lower=True)
    tok.fit_on_texts(tr["preprocessed_content"])
    pad = lambda s: keras.preprocessing.sequence.pad_sequences(tok.texts_to_sequences(s), padding="post", maxlen=MAX_LEN_CNN)
    Xtr_c, Xva_c, Xte_c = pad(tr["preprocessed_content"]), pad(va["preprocessed_content"]), pad(te["preprocessed_content"])
    cnn = keras.Sequential([
        layers.Input(shape=(MAX_LEN_CNN,)),
        layers.Embedding(len(tok.word_index) + 1, 50),
        layers.Dropout(0.2),
        layers.Conv1D(256, 3, padding="valid", activation="relu", strides=1),
        layers.GlobalMaxPooling1D(),
        layers.Dense(256), layers.Dropout(0.2), layers.Activation("relu"),
        layers.Dense(len(vocab), activation="sigmoid"),
    ])
    cnn.compile(loss="binary_crossentropy", optimizer="adam")
    es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    t0 = time.time()
    cnn.fit(Xtr_c, Ytr.toarray().astype("float32"), batch_size=32, epochs=EPOCHS_CNN,
            validation_data=(Xva_c, Yva.toarray().astype("float32")), callbacks=[es], verbose=2)
    print(f"trained in {(time.time() - t0) / 60:.1f} min")
    S_va = cnn.predict(Xva_c, batch_size=512, verbose=0); S_te = cnn.predict(Xte_c, batch_size=512, verbose=0)
    results.append(evaluate("TextCNN (2024 architecture)", S_va, S_te))
    print(results[-1])

# %% [markdown]
# ## PhoBERT (optional)

# %%
if RUN_PHOBERT:
    if USE_SEGMENTATION:
        os.system("pip -q install pyvi")
        from pyvi import ViTokenizer
        seg = lambda s: [ViTokenizer.tokenize(t) for t in s]
    else:
        seg = list
    import torch, torch.nn as nn, torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModel
    torch.manual_seed(SEED)
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("vinai/phobert-base-v2")
    enc = lambda texts: tok(seg(texts), truncation=True, max_length=MAX_LEN_BERT, padding="max_length", return_tensors="pt")
    Etr, Eva, Ete = enc(list(tr["text"])), enc(list(va["text"])), enc(list(te["text"]))

    class PhoBERTTagger(nn.Module):
        def __init__(self, n_labels):
            super().__init__()
            self.bert = AutoModel.from_pretrained("vinai/phobert-base-v2")
            self.head = nn.Linear(self.bert.config.hidden_size, n_labels)
        def forward(self, ids, mask):
            h = self.bert(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]
            return self.head(h)

    bert = PhoBERTTagger(len(vocab)).to(DEVICE)
    opt = torch.optim.AdamW([{"params": bert.bert.parameters(), "lr": 3e-5},
                             {"params": bert.head.parameters(), "lr": 1e-3}])
    scaler = torch.cuda.amp.GradScaler(enabled=DEVICE == "cuda")
    Ytr_t = torch.from_numpy(Ytr.toarray().astype(np.float32))

    def bert_predict(E, bs=64):
        bert.eval(); outs = []
        with torch.no_grad(), torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            for i in range(0, len(E["input_ids"]), bs):
                lo = bert(E["input_ids"][i:i + bs].to(DEVICE), E["attention_mask"][i:i + bs].to(DEVICE))
                outs.append(torch.sigmoid(lo).float().cpu().numpy())
        return np.vstack(outs)

    for epoch in range(EPOCHS_BERT):
        bert.train(); perm = torch.randperm(len(Ytr_t)); t0 = time.time()
        for i in range(0, len(perm), 32):
            idx = perm[i:i + 32]
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                lo = bert(Etr["input_ids"][idx].to(DEVICE), Etr["attention_mask"][idx].to(DEVICE))
                loss = F.binary_cross_entropy_with_logits(lo.float(), Ytr_t[idx].to(DEVICE))
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        print(f"epoch {epoch + 1} done in {time.time() - t0:.0f}s")
    results.append(evaluate("PhoBERT-base-v2", bert_predict(Eva), bert_predict(Ete)))
    print(results[-1])

# %%
if results:
    df = pd.DataFrame(results).set_index("model")
    (OUT / "metrics").mkdir(exist_ok=True)
    df.to_csv(OUT / "metrics" / "benchmark_gpu_test.csv")
    df[["rule (tuned on val)", "micro_f1", "macro_f1", "samples_f1", "P@5"]].round(4)
