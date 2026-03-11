"""
ambiguity_analysis.py
---------------------
Phase 2C: Label-ambiguity (prediction entropy) analysis.

Uses prediction entropy (H = -Σ p·log(p)) as a proxy for model uncertainty.
Compares entropy distributions between in-domain and OOD predictions using
KDE / violin plots, then surfaces the top-N confidently wrong examples as
qualitative case studies.

Usage
-----
    python -m src.analysis.ambiguity_analysis
"""

import os
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from datasets import load_dataset, concatenate_datasets

from src.config import (
    METRICS_DIR, PLOTS_DIR, SEED,
    IN_DOMAIN_DATASET, OOD_DATASET, OOD_SAMPLE_SIZE,
    ENTROPY_THRESHOLD, N_CASE_STUDIES, IN_DOMAIN_NAME, OOD_NAME,
)


def binary_entropy(prob_pos: np.ndarray) -> np.ndarray:
    """Shannon entropy of a Bernoulli distribution."""
    p = np.clip(prob_pos, 1e-10, 1 - 1e-10)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def plot_entropy_distributions(id_entropy, ood_entropy, save_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # ── KDE plot ──────────────────────────────────────────────────────────────
    ax = axes[0]
    sns.kdeplot(id_entropy,  ax=ax, label=IN_DOMAIN_NAME, color="#2196F3", fill=True, alpha=0.4)
    sns.kdeplot(ood_entropy, ax=ax, label=OOD_NAME,        color="#FF5722", fill=True, alpha=0.4)
    ax.axvline(ENTROPY_THRESHOLD, color="grey", linestyle="--", lw=1.5,
               label=f"High-entropy threshold ({ENTROPY_THRESHOLD:.2f})")
    ax.set_xlabel("Prediction Entropy (bits)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Prediction Entropy Distribution", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)

    # ── Violin plot ───────────────────────────────────────────────────────────
    ax2 = axes[1]
    data_dict = {
        "Domain": [IN_DOMAIN_NAME] * len(id_entropy) + [OOD_NAME] * len(ood_entropy),
        "Entropy": np.concatenate([id_entropy, ood_entropy]),
    }
    df = pd.DataFrame(data_dict)
    palette = {IN_DOMAIN_NAME: "#2196F3", OOD_NAME: "#FF5722"}
    sns.violinplot(data=df, x="Domain", y="Entropy", ax=ax2, palette=palette, inner="box")
    ax2.axhline(ENTROPY_THRESHOLD, color="grey", linestyle="--", lw=1.5,
                label=f"Threshold ({ENTROPY_THRESHOLD:.2f})")
    ax2.set_title("Entropy: Violin Plot", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Prediction Entropy (bits)", fontsize=12)
    ax2.legend(fontsize=9)

    plt.suptitle("Model Prediction Ambiguity: In-Domain vs. OOD",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Entropy distribution plot saved → {save_path}")


def run_ambiguity_analysis():
    print("\n[Phase 2C] Prediction Ambiguity / Entropy Analysis")

    # ── Load predictions ──────────────────────────────────────────────────────
    preds_path = os.path.join(METRICS_DIR, "predictions.csv")
    if not os.path.exists(preds_path):
        raise FileNotFoundError("Run `python -m src.evaluate` first.")
    preds_df = pd.read_csv(preds_path)

    id_df  = preds_df[preds_df["split"] == "in_domain"].reset_index(drop=True)
    ood_df = preds_df[preds_df["split"] == "out_of_domain"].reset_index(drop=True)

    id_entropy  = binary_entropy(id_df["prob_pos"].values)
    ood_entropy = binary_entropy(ood_df["prob_pos"].values)

    # ── Summary statistics ────────────────────────────────────────────────────
    def _stats(name, ent):
        return {
            "domain":           name,
            "mean_entropy":     float(np.mean(ent)),
            "median_entropy":   float(np.median(ent)),
            "high_entropy_pct": float((ent >= ENTROPY_THRESHOLD).mean() * 100),
        }

    id_stats  = _stats(IN_DOMAIN_NAME, id_entropy)
    ood_stats = _stats(OOD_NAME,       ood_entropy)

    print(f"\n  {'Metric':<25} {'In-Domain':>15} {'OOD':>15}")
    print("  " + "-" * 56)
    for key in ["mean_entropy", "median_entropy", "high_entropy_pct"]:
        print(f"  {key:<25} {id_stats[key]:>15.4f} {ood_stats[key]:>15.4f}")

    # KS-test: are the entropy distributions significantly different?
    ks_stat, ks_pval = stats.ks_2samp(id_entropy, ood_entropy)
    print(f"\n  KS-test statistic: {ks_stat:.4f}  p-value: {ks_pval:.4e}")

    # ── Load raw texts for case studies ──────────────────────────────────────
    raw_id    = load_dataset(*IN_DOMAIN_DATASET)["validation"]
    id_texts  = list(raw_id["sentence"])

    _ood_raw = load_dataset(*OOD_DATASET)
    raw_ood = _ood_raw["test"] if "test" in _ood_raw else _ood_raw["train"]
    raw_ood = raw_ood.filter(lambda x: x["label"] in (0, 2))
    half = min(OOD_SAMPLE_SIZE // 2, len(raw_ood) // 2)
    neg = raw_ood.filter(lambda x: x["label"] == 0).shuffle(seed=SEED).select(range(half))
    pos = raw_ood.filter(lambda x: x["label"] == 2).shuffle(seed=SEED).select(range(half))
    ood_subset   = concatenate_datasets([neg, pos]).shuffle(seed=SEED)
    ood_texts    = list(ood_subset["text"])

    # ── Case studies: high-entropy incorrect OOD predictions ──────────────────
    ood_df["entropy"] = ood_entropy
    wrong_ood = ood_df[ood_df["correct"] == 0].copy()
    wrong_ood = wrong_ood.sort_values("entropy", ascending=False).head(N_CASE_STUDIES)

    case_studies = []
    for _, row in wrong_ood.iterrows():
        idx = int(row.name)
        text = ood_texts[idx] if idx < len(ood_texts) else "N/A"
        case_studies.append({
            "text":       text[:200],
            "true_label": int(row["label"]),
            "predicted":  int(row["prediction"]),
            "entropy":    float(row["entropy"]),
            "prob_pos":   float(row["prob_pos"]),
        })

    print(f"\n  Top-{N_CASE_STUDIES} High-Entropy Incorrect OOD Predictions:")
    print("  " + "-" * 60)
    for i, cs in enumerate(case_studies, 1):
        label_str = "positive" if cs["true_label"] == 1 else "negative"
        pred_str  = "positive" if cs["predicted"]  == 1 else "negative"
        print(f"\n  [{i}] True: {label_str:<10} Pred: {pred_str:<10} Entropy: {cs['entropy']:.3f}")
        print(f"       Text: {cs['text'][:100]} …")

    # ── Save ──────────────────────────────────────────────────────────────────
    results = {
        "in_domain_stats":  id_stats,
        "ood_stats":        ood_stats,
        "ks_test":          {"statistic": ks_stat, "p_value": ks_pval},
        "case_studies":     case_studies,
    }
    out_path = os.path.join(METRICS_DIR, "ambiguity_analysis.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved → {out_path}")

    plot_entropy_distributions(
        id_entropy, ood_entropy,
        os.path.join(PLOTS_DIR, "entropy_distribution.png"),
    )
    print("Ambiguity analysis complete")
    return results


if __name__ == "__main__":
    run_ambiguity_analysis()
