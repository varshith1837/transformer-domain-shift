"""
rare_token_analysis.py
----------------------
Phase 2B: Rare-token / vocabulary-mismatch error analysis.

Builds a token frequency dictionary from the SST-2 training corpus,
then for each test sample computes the fraction of tokens that fall
in the bottom RARE_TOKEN_PERCENTILE% of frequency (rare tokens).

Samples are then binned into 4 rarity quartiles and error rates
per quartile are plotted for both domains.

Usage
-----
    python -m src.analysis.rare_token_analysis
"""

import os
import json
import collections

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm
from datasets import load_dataset, concatenate_datasets
from transformers import AutoTokenizer

from src.config import (
    MODEL_DIR, METRICS_DIR, PLOTS_DIR, SEED,
    IN_DOMAIN_DATASET, OOD_DATASET, OOD_SAMPLE_SIZE,
    RARE_TOKEN_PERCENTILE, IN_DOMAIN_NAME, OOD_NAME,
)


# ── Build frequency dictionary from training corpus ───────────────────────────
def build_freq_dict(tokenizer) -> dict:
    """
    Tokenise the full SST-2 training set and count token IDs.
    Returns a dict mapping token_id → int count.
    """
    print("  Building token frequency dictionary from SST-2 train …")
    raw = load_dataset(*IN_DOMAIN_DATASET)["train"]
    freq = collections.Counter()
    for sent in tqdm(raw["sentence"], desc="  Counting tokens", leave=False):
        ids = tokenizer.encode(sent, add_special_tokens=False)
        freq.update(ids)
    return dict(freq)


def compute_rarity_score(token_ids: list, freq: dict, threshold_count: int) -> float:
    """Fraction of tokens whose frequency ≤ threshold_count (rare)."""
    if len(token_ids) == 0:
        return 0.0
    rare = sum(1 for t in token_ids if freq.get(t, 0) <= threshold_count)
    return rare / len(token_ids)


def rarity_bin(score: float) -> str:
    if score == 0:
        return "Q1 (0% rare)"
    elif score <= 0.05:
        return "Q2 (1–5% rare)"
    elif score <= 0.15:
        return "Q3 (5–15% rare)"
    else:
        return "Q4 (>15% rare)"


RARITY_BINS_ORDER = ["Q1 (0% rare)", "Q2 (1–5% rare)", "Q3 (5–15% rare)", "Q4 (>15% rare)"]


def compute_bin_error_rates(texts, labels, predictions, tokenizer, freq, threshold):
    bin_errors = collections.defaultdict(list)
    for text, label, pred in zip(texts, labels, predictions):
        ids = tokenizer.encode(text, add_special_tokens=False)
        score = compute_rarity_score(ids, freq, threshold)
        bname = rarity_bin(score)
        bin_errors[bname].append(int(label != pred))  # 1 = error
    return {
        b: float(np.mean(v)) if v else 0.0
        for b, v in bin_errors.items()
    }


def plot_rare_token_errors(id_err: dict, ood_err: dict, save_path: str):
    x = np.arange(len(RARITY_BINS_ORDER))
    width = 0.35

    id_vals  = [id_err.get(b, 0)  for b in RARITY_BINS_ORDER]
    ood_vals = [ood_err.get(b, 0) for b in RARITY_BINS_ORDER]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - width/2, id_vals,  width, label=IN_DOMAIN_NAME, color="#2196F3", alpha=0.9)
    bars2 = ax.bar(x + width/2, ood_vals, width, label=OOD_NAME,        color="#FF5722", alpha=0.9)

    for bar in bars1 + bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.005, f"{h:.2f}",
                ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(RARITY_BINS_ORDER, fontsize=9)
    ax.set_ylabel("Error Rate (1 − Accuracy)", fontsize=12)
    ax.set_ylim(0, 1.0)
    ax.set_title("Error Rate by Rare-Token Density:\nIn-Domain vs. OOD",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Rare-token error plot saved → {save_path}")


def run_rare_token_analysis():
    print("\n[Phase 2B] Rare-Token Frequency Analysis")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

    # Build frequency dict
    freq = build_freq_dict(tokenizer)
    all_counts = np.array(list(freq.values()))
    threshold  = float(np.percentile(all_counts, RARE_TOKEN_PERCENTILE))
    print(f"  Rare-token count threshold (bottom {RARE_TOKEN_PERCENTILE}%): ≤ {threshold:.0f}")

    # ── Load raw texts ────────────────────────────────────────────────────────
    raw_id    = load_dataset(*IN_DOMAIN_DATASET)["validation"]
    id_texts  = raw_id["sentence"]
    id_labels = list(raw_id["label"])

    _ood_raw = load_dataset(*OOD_DATASET)
    raw_ood = _ood_raw["test"] if "test" in _ood_raw else _ood_raw["train"]
    raw_ood = raw_ood.filter(lambda x: x["label"] in (0, 2))
    half = min(OOD_SAMPLE_SIZE // 2, len(raw_ood) // 2)
    neg = raw_ood.filter(lambda x: x["label"] == 0).shuffle(seed=SEED).select(range(half))
    pos = raw_ood.filter(lambda x: x["label"] == 2).shuffle(seed=SEED).select(range(half))
    ood_subset = concatenate_datasets([neg, pos]).shuffle(seed=SEED)
    ood_texts  = ood_subset["text"]
    ood_labels = [0 if l == 0 else 1 for l in ood_subset["label"]]

    # ── Load predictions ──────────────────────────────────────────────────────
    preds_path = os.path.join(METRICS_DIR, "predictions.csv")
    if not os.path.exists(preds_path):
        raise FileNotFoundError("Run `python -m src.evaluate` first.")
    preds_df  = pd.read_csv(preds_path)
    id_preds  = preds_df[preds_df["split"] == "in_domain"]["prediction"].tolist()
    ood_preds = preds_df[preds_df["split"] == "out_of_domain"]["prediction"].tolist()

    # ── Compute error rates per bin ───────────────────────────────────────────
    id_err  = compute_bin_error_rates(id_texts,  id_labels,  id_preds,  tokenizer, freq, threshold)
    ood_err = compute_bin_error_rates(ood_texts, ood_labels, ood_preds, tokenizer, freq, threshold)

    # ── Print table ───────────────────────────────────────────────────────────
    print(f"\n  {'Rarity Bin':<22} {'In-Domain Error':>18} {'OOD Error':>12}")
    print("  " + "-" * 54)
    for b in RARITY_BINS_ORDER:
        print(f"  {b:<22} {id_err.get(b, 0.0):>18.4f} {ood_err.get(b, 0.0):>12.4f}")

    # ── Save ──────────────────────────────────────────────────────────────────
    results = {
        "threshold_count": threshold,
        "in_domain":       id_err,
        "out_of_domain":   ood_err,
    }
    out_path = os.path.join(METRICS_DIR, "rare_token_analysis.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved → {out_path}")

    plot_rare_token_errors(id_err, ood_err, os.path.join(PLOTS_DIR, "rare_token_error.png"))
    print("Rare-token analysis complete")
    return results


if __name__ == "__main__":
    run_rare_token_analysis()
