"""
evaluate.py
-----------
Loads the fine-tuned model and evaluates it on:
  1. SST-2 validation set (in-domain)
  2. Twitter Sentiment140 subset (out-of-domain)

Computes and saves:
  - Accuracy, Macro F1
  - Expected Calibration Error (ECE)
  - Confusion matrix (as JSON + PNG)
  - Per-sample predictions (saved as CSV for downstream analysis modules)

Usage
-----
    python -m src.evaluate
"""

import os
import json

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from torch.utils.data import DataLoader

from src.config import (
    MODEL_DIR, METRICS_DIR, PLOTS_DIR,
    IN_DOMAIN_NAME, OOD_NAME, SEED, ID2LABEL,
)
from src.data_loader import load_sst2, load_twitter_ood, get_tokenizer, set_seed


# ── ECE (Expected Calibration Error) ─────────────────────────────────────────
def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """
    Compute Expected Calibration Error.
    probs : (N,) array of predicted probability for the positive class
    labels: (N,) int array of ground-truth labels
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total = len(probs)
    for lo, hi in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        mask = (probs >= lo) & (probs < hi)
        if mask.sum() == 0:
            continue
        bin_conf  = probs[mask].mean()
        bin_acc   = labels[mask].mean()
        ece += (mask.sum() / total) * abs(bin_conf - bin_acc)
    return float(ece)


# ── Calibration curve ─────────────────────────────────────────────────────────
def plot_calibration_curve(
    id_probs, id_labels, ood_probs, ood_labels, save_path: str
):
    """Reliability diagram: confidence vs. accuracy for both domains."""
    n_bins = 15
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bin_boundaries[:-1] + bin_boundaries[1:]) / 2

    def _bucket(probs, labels):
        accs = []
        for lo, hi in zip(bin_boundaries[:-1], bin_boundaries[1:]):
            mask = (probs >= lo) & (probs < hi)
            accs.append(labels[mask].mean() if mask.sum() > 0 else np.nan)
        return np.array(accs)

    id_accs  = _bucket(id_probs,  np.array(id_labels))
    ood_accs = _bucket(ood_probs, np.array(ood_labels))

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration", lw=1.5)
    ax.plot(bin_centers, id_accs,  "o-", label=IN_DOMAIN_NAME, color="#2196F3")
    ax.plot(bin_centers, ood_accs, "s-", label=OOD_NAME,        color="#FF5722")
    ax.set_xlabel("Mean Predicted Confidence", fontsize=12)
    ax.set_ylabel("Fraction Positive (Accuracy)", fontsize=12)
    ax.set_title("Reliability Diagram — In-Domain vs. OOD", fontsize=13, fontweight="bold")
    ax.legend()
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Calibration curve saved → {save_path}")


# ── Confusion matrix ──────────────────────────────────────────────────────────
def plot_confusion_matrices(id_preds, id_labels, ood_preds, ood_labels, save_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, preds, labels, title in [
        (axes[0], id_preds,  id_labels,  f"In-Domain ({IN_DOMAIN_NAME})"),
        (axes[1], ood_preds, ood_labels, f"OOD ({OOD_NAME})"),
    ]:
        cm = confusion_matrix(labels, preds)
        disp = ConfusionMatrixDisplay(cm, display_labels=["Negative", "Positive"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(title, fontsize=11, fontweight="bold")
    plt.suptitle("Confusion Matrices", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Confusion matrices saved → {save_path}")


# ── Inference loop ────────────────────────────────────────────────────────────
@torch.no_grad()
def run_inference(model, dataloader, device):
    """Returns (all_logits, all_labels) as numpy arrays."""
    model.eval()
    all_logits, all_labels = [], []
    for batch in tqdm(dataloader, desc="  Inference", leave=False):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"]

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        all_logits.append(outputs.logits.cpu().numpy())
        all_labels.append(labels.numpy())

    return np.concatenate(all_logits), np.concatenate(all_labels)


# ── Main ──────────────────────────────────────────────────────────────────────
def evaluate():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  Evaluation — device: {device}")
    print(f"{'='*60}\n")

    # Load model
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.to(device)
    model.eval()

    # Load datasets
    from src.data_loader import EVAL_BATCH_SIZE
    _, eval_ds  = load_sst2()
    ood_ds      = load_twitter_ood()
    from torch.utils.data import DataLoader
    from src.config import EVAL_BATCH_SIZE
    eval_loader = DataLoader(eval_ds, batch_size=EVAL_BATCH_SIZE, shuffle=False)
    ood_loader  = DataLoader(ood_ds,  batch_size=EVAL_BATCH_SIZE, shuffle=False)

    # Run inference
    print("Running in-domain inference …")
    id_logits, id_labels = run_inference(model, eval_loader, device)
    print("Running OOD inference …")
    ood_logits, ood_labels = run_inference(model, ood_loader, device)

    # Softmax probabilities
    def softmax(x):
        e = np.exp(x - x.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    id_probs  = softmax(id_logits)
    ood_probs = softmax(ood_logits)

    id_preds  = id_probs.argmax(axis=1)
    ood_preds = ood_probs.argmax(axis=1)

    # ── Metrics ──────────────────────────────────────────────────────────────
    results = {
        "in_domain": {
            "domain":   IN_DOMAIN_NAME,
            "n_samples": len(id_labels),
            "accuracy": float(accuracy_score(id_labels, id_preds)),
            "macro_f1": float(f1_score(id_labels, id_preds, average="macro")),
            "ece":      compute_ece(id_probs[:, 1], id_labels),
        },
        "out_of_domain": {
            "domain":   OOD_NAME,
            "n_samples": len(ood_labels),
            "accuracy": float(accuracy_score(ood_labels, ood_preds)),
            "macro_f1": float(f1_score(ood_labels, ood_preds, average="macro")),
            "ece":      compute_ece(ood_probs[:, 1], ood_labels),
        },
    }

    # ── Pretty-print ──────────────────────────────────────────────────────────
    print("\n" + "-" * 55)
    print(f"{'Metric':<20} {'In-Domain':>15} {'OOD':>15}")
    print("-" * 55)
    for metric in ["accuracy", "macro_f1", "ece"]:
        id_val  = results["in_domain"][metric]
        ood_val = results["out_of_domain"][metric]
        delta   = ood_val - id_val
        delta_str = f"({delta:+.4f})"
        print(f"{metric:<20} {id_val:>15.4f} {ood_val:>15.4f}  {delta_str}")
    print("-" * 55)

    # ── Save metrics JSON ─────────────────────────────────────────────────────
    metrics_path = os.path.join(METRICS_DIR, "eval_results.json")
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Metrics saved → {metrics_path}")

    # ── Save per-sample predictions CSV (used by analysis modules) ────────────
    id_df = pd.DataFrame({
        "split":      "in_domain",
        "label":       id_labels,
        "prediction":  id_preds,
        "prob_neg":    id_probs[:, 0],
        "prob_pos":    id_probs[:, 1],
        "correct":     (id_preds == id_labels).astype(int),
        "entropy":     -np.sum(id_probs * np.log(id_probs + 1e-12), axis=1),
    })
    ood_df = pd.DataFrame({
        "split":      "out_of_domain",
        "label":       ood_labels,
        "prediction":  ood_preds,
        "prob_neg":    ood_probs[:, 0],
        "prob_pos":    ood_probs[:, 1],
        "correct":     (ood_preds == ood_labels).astype(int),
        "entropy":     -np.sum(ood_probs * np.log(ood_probs + 1e-12), axis=1),
    })
    preds_df = pd.concat([id_df, ood_df], ignore_index=True)
    preds_path = os.path.join(METRICS_DIR, "predictions.csv")
    preds_df.to_csv(preds_path, index=False)
    print(f"  Per-sample predictions saved → {preds_path}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_confusion_matrices(
        id_preds, id_labels, ood_preds, ood_labels,
        os.path.join(PLOTS_DIR, "confusion_matrices.png"),
    )
    plot_calibration_curve(
        id_probs[:, 1], id_labels, ood_probs[:, 1], ood_labels,
        os.path.join(PLOTS_DIR, "calibration_curve.png"),
    )

    print("\nEvaluation complete ✓")
    return results, preds_df


if __name__ == "__main__":
    evaluate()
