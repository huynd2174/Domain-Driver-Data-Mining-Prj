# %% [markdown]
# # Optional GPU experiments: TextCNN and PhoBERT for Vietnamese tag prediction
#
# **Status: NOT EXECUTED by the author.** This notebook is provided as a ready-to-run experiment for a
# Kaggle GPU (T4 / P100). It reuses exactly the same cleaning, de-duplication, split, label vocabulary and
# validation-tuned decision rule as `00_complete_analysis.ipynb`, so its test metrics are directly
# comparable with the CPU benchmark. No result from this notebook is quoted in the README or CV until it
# has been run.
#
# * **TextCNN** (Kim, 2014) re-implements the 2024 team model in PyTorch, but with a proper validation
#   split for early stopping and threshold tuning (the 2024 notebook tuned on its test split).
# * **PhoBERT-base** (`vinai/phobert-base-v2`) fine-tuned with a sigmoid multi-label head. Needs internet
#   to download weights; PhoBERT expects word-segmented input, so `USE_SEGMENTATION` installs `pyvi`.

# %%
import os, sys, time, json, random
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp

SEED = 42
TOP_K_LABELS = 3000
RUN_TEXTCNN = True
RUN_PHOBERT = False          # set True on a GPU session with internet enabled
USE_SEGMENTATION = True      # PhoBERT only
MAX_LEN_CNN, MAX_LEN_BERT = 400, 256
EPOCHS_CNN, EPOCHS_BERT = 10, 3

for cand in [Path.cwd() / "src", Path.cwd().parent / "src", Path("/kaggle/working/src")]:
    if (cand / "vnnews").exists():
        sys.path.insert(0, str(cand)); break

# %%
# __EMBED_VNNEWS__

# %%
import torch, torch.nn as nn, torch.nn.functional as F
from vnnews import data_loader, dataset, labels as lab, evaluation as ev

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE)
OUT = data_loader.output_dir()

raw = data_loader.read_articles(data_loader.find_file(data_loader.TRAIN_FILE))
clean, _ = dataset.prepare(raw, min_words=20)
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
# ## TextCNN

# %%
if RUN_TEXTCNN:
    from collections import Counter
    cnt = Counter(w for t in tr["text"] for w in t.split())
    itos = ["<pad>", "<unk>"] + [w for w, c in cnt.items() if c >= 3]
    stoi = {w: i for i, w in enumerate(itos)}
    def encode(texts):
        X = np.zeros((len(texts), MAX_LEN_CNN), dtype=np.int64)
        for i, t in enumerate(texts):
            ids = [stoi.get(w, 1) for w in t.split()[:MAX_LEN_CNN]]
            X[i, :len(ids)] = ids
        return torch.from_numpy(X)
    Xtr_t, Xva_t, Xte_t = encode(tr["text"]), encode(va["text"]), encode(te["text"])

    class TextCNN(nn.Module):
        def __init__(self, n_vocab, n_labels, emb=128, filters=256, sizes=(2, 3, 4), drop=0.3):
            super().__init__()
            self.emb = nn.Embedding(n_vocab, emb, padding_idx=0)
            self.convs = nn.ModuleList([nn.Conv1d(emb, filters, k) for k in sizes])
            self.drop = nn.Dropout(drop)
            self.out = nn.Linear(filters * len(sizes), n_labels)
        def forward(self, x):
            e = self.emb(x).transpose(1, 2)
            h = torch.cat([F.relu(c(e)).max(dim=2).values for c in self.convs], dim=1)
            return self.out(self.drop(h))

    def predict(model, X, bs=512):
        model.eval(); outs = []
        with torch.no_grad():
            for i in range(0, len(X), bs):
                outs.append(torch.sigmoid(model(X[i:i + bs].to(DEVICE))).float().cpu().numpy())
        return np.vstack(outs)

    model = TextCNN(len(itos), len(vocab)).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Ytr_t = torch.from_numpy(Ytr.toarray().astype(np.float32))
    best, best_state, patience = -1, None, 0
    for epoch in range(EPOCHS_CNN):
        model.train(); perm = torch.randperm(len(Xtr_t)); t0 = time.time()
        for i in range(0, len(perm), 128):
            idx = perm[i:i + 128]
            loss = F.binary_cross_entropy_with_logits(model(Xtr_t[idx].to(DEVICE)), Ytr_t[idx].to(DEVICE))
            opt.zero_grad(); loss.backward(); opt.step()
        f = ev.tune_topk(predict(model, Xva_t), Yva, k_max=25)["micro_f1"]
        print(f"epoch {epoch + 1}: val micro-F1 {f:.4f} ({time.time() - t0:.0f}s)")
        if f > best:
            best, patience = f, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 2:
                break
    model.load_state_dict(best_state)
    results.append(evaluate("TextCNN (PyTorch)", predict(model, Xva_t), predict(model, Xte_t)))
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
    from transformers import AutoTokenizer, AutoModel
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
