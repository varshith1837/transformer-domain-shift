"""
attention_analysis.py
---------------------
Phase 3D: Attention-map analysis.

Hooks into the last 3 transformer layers to extract per-head attention
weights. Averages over heads to produce a single [seq_len x seq_len]
matrix per layer, then takes the CLS row to get token-level attention.

Produces:
  - 4-panel heatmap figure (correct in-domain / wrong in-domain /
    correct OOD / wrong OOD) saved to outputs/plots/

Usage
-----
    python -m src.analysis.attention_analysis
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
from datasets import load_dataset, concatenate_datasets
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from src.config import (
    MODEL_DIR, METRICS_DIR, PLOTS_DIR, SEED, MAX_SEQ_LEN,
    IN_DOMAIN_DATASET, OOD_DATASET, OOD_SAMPLE_SIZE,
    IN_DOMAIN_NAME, OOD_NAME,
)


# ── Attention extraction via output_attentions ────────────────────────────────
@torch.no_grad()
def get_attention_for_sample(model, tokenizer, text: str, device):
    """
    Returns:
        tokens     : list of decoded token strings
        attentions : tuple of (num_heads, seq_len, seq_len) per layer
    """
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_SEQ_LEN,
        padding=False,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    outputs = model(**inputs, output_attentions=True)

    # tokens (strip [CLS] and [SEP] for display but keep for attention)
    token_ids = inputs["input_ids"][0].cpu().numpy()
    tokens = tokenizer.convert_ids_to_tokens(token_ids)

    # attentions: tuple of (1, num_heads, seq_len, seq_len) → drop batch dim
    attentions = [a.squeeze(0).cpu().numpy() for a in outputs.attentions]
    return tokens, attentions


def head_averaged_cls_attention(attentions, layer_idx: int = -1) -> np.ndarray:
    """
    Average over heads in the specified layer, return CLS row → shape (seq_len,).
    """
    layer_attn = attentions[layer_idx]   # (num_heads, seq_len, seq_len)
    avg = layer_attn.mean(axis=0)        # (seq_len, seq_len)
    return avg[0]                        # CLS row


def plot_attention_heatmaps(examples: list, save_path: str):
    """
    examples: list of dicts with keys:
        title, tokens, cls_attention
    Plots as a 2×2 grid of bar charts (token-level CLS attention).
    """
    n = len(examples)
    ncols = 2
    nrows = (n + 1) // 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 4 * nrows))
    axes = axes.flatten()

    colors = {
        "Correct — In-Domain": "#2196F3",
        "Incorrect — In-Domain": "#78909C",
        "Correct — OOD": "#4CAF50",
        "Incorrect — OOD": "#FF5722",
    }

    for ax, ex in zip(axes, examples):
        tokens  = ex["tokens"]
        attn    = ex["cls_attention"]
        # Trim to non-padding tokens
        valid   = [t for t in tokens if t != "[PAD]"]
        attn_v  = attn[:len(valid)]

        color = colors.get(ex["title"], "#999")
        bars = ax.bar(range(len(valid)), attn_v, color=color, alpha=0.85)
        ax.set_xticks(range(len(valid)))
        ax.set_xticklabels(valid, rotation=60, ha="right", fontsize=7)
        ax.set_ylabel("CLS Attention", fontsize=9)
        ax.set_title(ex["title"], fontsize=10, fontweight="bold", color=color)
        ax.set_ylim(0, attn_v.max() * 1.25 if attn_v.max() > 0 else 0.1)
        ax.grid(axis="y", alpha=0.3)

    # Hide unused axes
    for ax in axes[n:]:
        ax.set_visible(False)

    plt.suptitle("CLS Token Attention (Last Layer, Averaged Heads)\n"
                 "In-Domain vs. OOD  ·  Correct vs. Incorrect",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Attention heatmaps saved → {save_path}")


def _pick_example(df, texts, correct: int):
    """Pick one row matching `correct` flag, return (text, row)."""
    sub = df[df["correct"] == correct].sample(1, random_state=SEED)
    idx = int(sub.index[0])
    return texts[idx] if idx < len(texts) else "example text", sub.iloc[0]


def run_attention_analysis():
    print("\n[Phase 3D] Attention Map Analysis")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model     = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.to(device)
    model.eval()

    # ── Load raw texts ────────────────────────────────────────────────────────
    raw_id    = load_dataset(*IN_DOMAIN_DATASET)["validation"]
    id_texts  = list(raw_id["sentence"])

    _ood_raw = load_dataset(*OOD_DATASET)
    raw_ood = _ood_raw["test"] if "test" in _ood_raw else _ood_raw["train"]
    raw_ood = raw_ood.filter(lambda x: x["label"] in (0, 2))
    half    = min(OOD_SAMPLE_SIZE // 2, len(raw_ood) // 2)
    neg     = raw_ood.filter(lambda x: x["label"] == 0).shuffle(seed=SEED).select(range(half))
    pos     = raw_ood.filter(lambda x: x["label"] == 2).shuffle(seed=SEED).select(range(half))
    ood_texts = list(concatenate_datasets([neg, pos]).shuffle(seed=SEED)["text"])

    # ── Load predictions ──────────────────────────────────────────────────────
    preds_df = pd.read_csv(os.path.join(METRICS_DIR, "predictions.csv"))
    id_df    = preds_df[preds_df["split"] == "in_domain"].reset_index(drop=True)
    ood_df   = preds_df[preds_df["split"] == "out_of_domain"].reset_index(drop=True)

    # ── Pick 4 representative examples ───────────────────────────────────────
    examples_spec = [
        (id_df,  id_texts,  1, "Correct — In-Domain"),
        (id_df,  id_texts,  0, "Incorrect — In-Domain"),
        (ood_df, ood_texts, 1, "Correct — OOD"),
        (ood_df, ood_texts, 0, "Incorrect — OOD"),
    ]

    examples = []
    for df, texts, correct_flag, title in examples_spec:
        text, row = _pick_example(df, texts, correct_flag)
        tokens, attentions = get_attention_for_sample(model, tokenizer, text[:300], device)
        cls_attn = head_averaged_cls_attention(attentions, layer_idx=-1)
        examples.append({
            "title":        title,
            "text":         text[:200],
            "true_label":   int(row["label"]),
            "prediction":   int(row["prediction"]),
            "tokens":       tokens,
            "cls_attention": cls_attn,
        })
        print(f"  [{title}]  text: {text[:60]} …")

    # ── Plot ──────────────────────────────────────────────────────────────────
    plot_attention_heatmaps(examples, os.path.join(PLOTS_DIR, "attention_heatmaps.png"))

    # ── Save text summary ─────────────────────────────────────────────────────
    summary = [
        {k: v for k, v in ex.items() if k not in ("tokens", "cls_attention")}
        for ex in examples
    ]
    out_path = os.path.join(METRICS_DIR, "attention_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Summary saved → {out_path}")
    print("Attention analysis complete ✓")
    return examples


if __name__ == "__main__":
    run_attention_analysis()
