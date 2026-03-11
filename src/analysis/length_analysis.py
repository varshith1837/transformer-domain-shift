"""
length_analysis.py
------------------
Phase 2A: Sentence-length error analysis.

Buckets test samples by number of tokens (short / medium / long) and
compares per-bucket accuracy between in-domain (SST-2) and out-of-domain
(Twitter). Produces a grouped bar chart saved to outputs/plots/.

Usage
-----
    python -m src.analysis.length_analysis
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoTokenizer
from datasets import load_dataset
from datasets import concatenate_datasets

from src.config import (
    MODEL_DIR, METRICS_DIR, PLOTS_DIR, SEED,
    IN_DOMAIN_DATASET, OOD_DATASET, OOD_SAMPLE_SIZE,
    LENGTH_BUCKETS, IN_DOMAIN_NAME, OOD_NAME,
)


def bucket_name(n_tokens: int) -> str:
    for name, (lo, hi) in LENGTH_BUCKETS.items():
        if lo <= n_tokens < hi:
            return name
    return "long"


def get_token_lengths(texts, tokenizer):
    """Return list of token counts (excluding special tokens) for each text."""
    lengths = []
    for text in texts:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        lengths.append(len(tokens))
    return lengths


def compute_bucket_accuracy(texts, labels, predictions, tokenizer):
    """
    Returns a dict: {bucket_name: accuracy} for the given data split.
    """
    lengths = get_token_lengths(texts, tokenizer)
    bucket_correct = {k: [] for k in LENGTH_BUCKETS}
    for text, label, pred, length in zip(texts, labels, predictions, lengths):
        bname = bucket_name(length)
        bucket_correct[bname].append(int(label == pred))
    return {
        k: float(np.mean(v)) if v else 0.0
        for k, v in bucket_correct.items()
    }


def plot_length_accuracy(id_accs: dict, ood_accs: dict, save_path: str):
    buckets = list(LENGTH_BUCKETS.keys())
    x = np.arange(len(buckets))
    width = 0.35

    id_vals  = [id_accs[b]  for b in buckets]
    ood_vals = [ood_accs[b] for b in buckets]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width/2, id_vals,  width, label=IN_DOMAIN_NAME, color="#2196F3", alpha=0.9)
    bars2 = ax.bar(x + width/2, ood_vals, width, label=OOD_NAME,        color="#FF5722", alpha=0.9)

    # Annotate bars
    for bar in bars1 + bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.01, f"{h:.2f}",
                ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([
        f"Short\n(≤20 tokens)",
        f"Medium\n(20–50 tokens)",
        f"Long\n(>50 tokens)",
    ], fontsize=10)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_ylim(0, 1.1)
    ax.set_title("Per-Bucket Accuracy by Sentence Length:\nIn-Domain vs. OOD",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Length accuracy plot saved → {save_path}")


def run_length_analysis():
    print("\n[Phase 2A] Sentence-Length Error Analysis")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

    # ── Load raw texts ────────────────────────────────────────────────────────
    raw_id  = load_dataset(*IN_DOMAIN_DATASET)["validation"]
    id_texts  = raw_id["sentence"]
    id_labels = list(raw_id["label"])

    _ood_raw = load_dataset(*OOD_DATASET)
    raw_ood = _ood_raw["test"] if "test" in _ood_raw else _ood_raw["train"]
    raw_ood = raw_ood.filter(lambda x: x["label"] in (0, 2))
    half    = min(OOD_SAMPLE_SIZE // 2, len(raw_ood) // 2)
    neg = raw_ood.filter(lambda x: x["label"] == 0).shuffle(seed=SEED).select(range(half))
    pos = raw_ood.filter(lambda x: x["label"] == 2).shuffle(seed=SEED).select(range(half))
    ood_subset  = concatenate_datasets([neg, pos]).shuffle(seed=SEED)
    ood_texts   = ood_subset["text"]
    ood_labels  = [0 if l == 0 else 1 for l in ood_subset["label"]]

    # ── Load predictions from evaluate.py output CSV ──────────────────────────
    preds_path = os.path.join(METRICS_DIR, "predictions.csv")
    if not os.path.exists(preds_path):
        raise FileNotFoundError(
            f"predictions.csv not found at {preds_path}.\n"
            "Please run `python -m src.evaluate` first."
        )
    preds_df = pd.read_csv(preds_path)
    id_preds  = preds_df[preds_df["split"] == "in_domain"]["prediction"].tolist()
    ood_preds = preds_df[preds_df["split"] == "out_of_domain"]["prediction"].tolist()

    # Align lengths (predictions CSV is in same order as datasets)
    assert len(id_preds)  == len(id_texts),  "Mismatch: in-domain predictions vs texts"
    assert len(ood_preds) == len(ood_texts), "Mismatch: OOD predictions vs texts"

    # ── Compute bucket accuracies ─────────────────────────────────────────────
    id_accs  = compute_bucket_accuracy(id_texts,  id_labels,  id_preds,  tokenizer)
    ood_accs = compute_bucket_accuracy(ood_texts, ood_labels, ood_preds, tokenizer)

    # ── Print table ───────────────────────────────────────────────────────────
    print(f"\n  {'Bucket':<12} {'In-Domain':>12} {'OOD':>12} {'Delta':>12}")
    print("  " + "-" * 48)
    for b in LENGTH_BUCKETS:
        delta = ood_accs[b] - id_accs[b]
        print(f"  {b:<12} {id_accs[b]:>12.4f} {ood_accs[b]:>12.4f} {delta:>+12.4f}")

    # ── Save results ──────────────────────────────────────────────────────────
    results = {"in_domain": id_accs, "out_of_domain": ood_accs}
    out_path = os.path.join(METRICS_DIR, "length_analysis.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved → {out_path}")

    plot_length_accuracy(id_accs, ood_accs, os.path.join(PLOTS_DIR, "length_accuracy.png"))
    print("Length analysis complete")
    return results


if __name__ == "__main__":
    run_length_analysis()
