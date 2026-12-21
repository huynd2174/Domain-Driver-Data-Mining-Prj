"""Re-draw the headline charts from the metric tables in reports/metrics.

The Kaggle run writes all figures to /kaggle/working/outputs/figures. This script draws the README
charts from the CSVs copied out of that run, so the repository figures match the reported numbers.

    python scripts/plot_reported_metrics.py
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vnnews import viz  # noqa: E402

MET, FIG = ROOT / "reports" / "metrics", ROOT / "reports" / "figures"


def main() -> None:
    viz.set_style()
    FIG.mkdir(parents=True, exist_ok=True)
    bench = pd.read_csv(MET / "benchmark_test.csv", index_col="model")

    # 1. original protocol vs fixed protocol, same models
    rep = pd.read_csv(MET / "original_protocol_reproduction.csv", index_col="model")
    rows = [("SGDClassifier", rep.loc["SGDClassifier (2024 config)", "2024 reported micro_f1"],
             rep.loc["SGDClassifier (2024 config)", "micro_f1"], bench.loc["SGDClassifier", "micro_f1"]),
            ("Logistic Regression", rep.loc["LogisticRegression (2024 config)", "2024 reported micro_f1"],
             rep.loc["LogisticRegression (2024 config)", "micro_f1"], bench.loc["Logistic Regression", "micro_f1"])]
    cnn_rep, gpu = MET / "cnn_original_reproduction.csv", MET / "benchmark_gpu_test.csv"
    if cnn_rep.exists() and gpu.exists():  # GPU notebook results, when available
        c = pd.read_csv(cnn_rep, index_col="run").loc["CNN ver1"]
        g = pd.read_csv(gpu, index_col="model")
        rows.append(("TextCNN (ver1)", c["2024 reported micro_f1"], c["micro_f1"], g["micro_f1"].iloc[0]))
        bench = pd.concat([bench, g.rename(index=lambda m: "TextCNN (GPU)")[["micro_f1", "macro_f1"]]])
    fig, ax = plt.subplots(figsize=(8, 1.4 + 1.1 * len(rows)))
    y = np.arange(len(rows)); h = 0.26
    labels = ["2024 reported", "2024 code re-run", "fixed protocol, tuned on validation"]
    for i, lab in enumerate(labels):
        vals = [r[i + 1] for r in rows]
        ax.barh(y + (1 - i) * h, vals, height=h - 0.03, color=viz.PALETTE[i], label=lab)
        for yy, v in zip(y + (1 - i) * h, vals):
            ax.text(v, yy, f" {v:.3f}", va="center", fontsize=8, color=viz.TEXT)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.grid(axis="y", visible=False)
    ax.set(xlabel="test micro-F1", title="Original models: reported, reproduced, and with the fixed protocol")
    ax.legend(loc="upper right", fontsize=8); ax.set_xlim(0, 0.8)
    fig.tight_layout(); viz.save(fig, "reported_original_vs_fixed", FIG); plt.close(fig)

    # 2. model benchmark
    b = bench.drop(index=[i for i in bench.index if "@2024" in i]).sort_values("micro_f1")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    yy = np.arange(len(b)); h = 0.38
    ax.barh(yy + h / 2, b["micro_f1"], height=h, color=viz.PALETTE[0], label="micro-F1")
    ax.barh(yy - h / 2, b["macro_f1"], height=h, color=viz.PALETTE[1], label="macro-F1")
    for i, (a, m) in enumerate(zip(b["micro_f1"], b["macro_f1"])):
        ax.text(a, i + h / 2, f" {a:.3f}", va="center", fontsize=8, color=viz.TEXT)
        ax.text(m, i - h / 2, f" {m:.3f}", va="center", fontsize=8, color=viz.TEXT)
    ax.set_yticks(yy); ax.set_yticklabels(b.index); ax.grid(axis="y", visible=False)
    ax.set(xlabel="F1 on the test split", title="Fixed protocol: 6,704 tags, 9,779 test articles, decision tuned on validation")
    ax.legend(loc="lower right"); ax.set_xlim(0, 0.7)
    fig.tight_layout(); viz.save(fig, "reported_model_benchmark", FIG); plt.close(fig)

    # 3. F1 by tag frequency
    fb = pd.read_csv(MET / "f1_by_frequency_bucket.csv", index_col="bucket")
    models = [c for c in fb.columns if c != "labels_in_bucket"]
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(fb))
    for i, m in enumerate(models):
        ax.plot(x, fb[m], marker="o", ms=5, lw=2, color=viz.PALETTE[i], label=m)
    ax.set_xticks(x); ax.set_xticklabels([f"{b}\n({n:,} tags)" for b, n in zip(fb.index, fb["labels_in_bucket"])])
    ax.set(xlabel="training occurrences of the tag", ylabel="mean per-tag F1 (test)", title="Rare tags are where models differ most")
    ax.legend(fontsize=8, ncol=2); ax.set_ylim(0, 0.85)
    fig.tight_layout(); viz.save(fig, "reported_f1_by_frequency", FIG); plt.close(fig)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
