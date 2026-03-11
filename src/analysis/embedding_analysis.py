"""
embedding_analysis.py
---------------------
Phase 3E: Representation-space analysis.

Extracts [CLS] token embeddings from the final transformer layer for all
test samples (both domains), then:
  1. PCA (2D) — coloured by domain and by correctness
  2. t-SNE (2D) — same colouring
  3. Layer-wise cosine similarity — reveals at which transformer layer
     the in-domain / OOD representations begin to diverge

Usage
-----
    python -m src.analysis.embedding_analysis
"""

import os
import json

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity
from datasets import load_dataset, concatenate_datasets
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import DataLoader

from src.config import (
    MODEL_DIR, METRICS_DIR, PLOTS_DIR, SEED, MAX_SEQ_LEN,
    IN_DOMAIN_DATASET, OOD_DATASET, OOD_SAMPLE_SIZE, EVAL_BATCH_SIZE,
    IN_DOMAIN_NAME, OOD_NAME,
)
from src.data_loader import load_sst2, load_twitter_ood


# ── Embedding extraction ──────────────────────────────────────────────────────
@torch.no_grad()
def extract_cls_embeddings(model, dataloader, device, num_layers: int = 12):
    """
    Extracts [CLS] embeddings from ALL hidden layers.

    Returns
    -------
    embeddings_all_layers : list of (N, hidden_size) arrays, one per layer
    labels                : (N,) int array
    """
    model.eval()
    layer_embeds = [[] for _ in range(num_layers)]
    all_labels = []

    for batch in tqdm(dataloader, desc="  Extracting embeddings", leave=False):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].numpy()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        hidden_states = outputs.hidden_states  # tuple: (embed_layer, layer1, …, layer12)
        # hidden_states[0] is embedding layer; hidden_states[1..12] are transformer layers
        for i in range(num_layers):
            cls = hidden_states[i + 1][:, 0, :].cpu().numpy()  # (batch, hidden)
            layer_embeds[i].append(cls)
        all_labels.append(labels)

    layer_embeds = [np.concatenate(e, axis=0) for e in layer_embeds]
    all_labels   = np.concatenate(all_labels)
    return layer_embeds, all_labels


# ── Scatter plot helper ───────────────────────────────────────────────────────
def _scatter_panel(ax, xy, domain_flags, correct_flags, title):
    """
    4-category scatter: domain × correctness.
    domain_flags:  1 = in-domain, 0 = OOD
    correct_flags: 1 = correct,   0 = incorrect
    """
    categories = {
        ("In-Domain", "Correct"):    ("#2196F3", "o", 25),
        ("In-Domain", "Incorrect"):  ("#78909C", "x", 35),
        ("OOD",       "Correct"):    ("#4CAF50", "^", 25),
        ("OOD",       "Incorrect"):  ("#FF5722", "s", 35),
    }
    for (domain, correctness), (color, marker, size) in categories.items():
        d_flag = 1 if domain == "In-Domain" else 0
        c_flag = 1 if correctness == "Correct" else 0
        mask = (domain_flags == d_flag) & (correct_flags == c_flag)
        if mask.sum() == 0:
            continue
        ax.scatter(
            xy[mask, 0], xy[mask, 1],
            c=color, marker=marker, s=size, alpha=0.5,
            label=f"{domain} / {correctness}",
        )
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(fontsize=7, markerscale=1.2)
    ax.set_xticks([]); ax.set_yticks([])


# ── PCA & t-SNE plots ─────────────────────────────────────────────────────────
def plot_pca_tsne(
    last_layer_embeds, domain_flags, correct_flags, save_pca: str, save_tsne: str
):
    # PCA
    print("  Running PCA …")
    pca = PCA(n_components=2, random_state=SEED)
    pca_xy = pca.fit_transform(last_layer_embeds)
    expl   = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(7, 6))
    _scatter_panel(ax, pca_xy, domain_flags, correct_flags,
                   f"PCA — [{expl[0]:.1%} / {expl[1]:.1%} variance explained]")
    plt.suptitle("[CLS] Embedding Space (PCA): In-Domain vs. OOD",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_pca, dpi=150)
    plt.close()
    print(f"  PCA plot saved → {save_pca}")

    # t-SNE
    print("  Running t-SNE (this takes ~60–120 s on CPU) …")
    # For speed, run PCA to 50 dims first, then t-SNE
    pca50 = PCA(n_components=min(50, last_layer_embeds.shape[1]), random_state=SEED)
    reduced = pca50.fit_transform(last_layer_embeds)
    tsne = TSNE(n_components=2, perplexity=40, n_iter=1000, random_state=SEED, verbose=0)
    tsne_xy = tsne.fit_transform(reduced)

    fig, ax = plt.subplots(figsize=(7, 6))
    _scatter_panel(ax, tsne_xy, domain_flags, correct_flags,
                   "t-SNE (perplexity=40, 1000 iter)")
    plt.suptitle("[CLS] Embedding Space (t-SNE): In-Domain vs. OOD",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_tsne, dpi=150)
    plt.close()
    print(f"  t-SNE plot saved → {save_tsne}")


# ── Layer-wise cosine similarity ──────────────────────────────────────────────
def plot_layerwise_similarity(
    id_layer_embeds, ood_layer_embeds, save_path: str
):
    """
    Compute mean cosine similarity between centroids of in-domain and OOD
    [CLS] embeddings at each layer.
    """
    num_layers = len(id_layer_embeds)
    sims = []
    for l in range(num_layers):
        id_centroid  = id_layer_embeds[l].mean(axis=0, keepdims=True)
        ood_centroid = ood_layer_embeds[l].mean(axis=0, keepdims=True)
        sim = cosine_similarity(id_centroid, ood_centroid)[0, 0]
        sims.append(float(sim))

    layers = list(range(1, num_layers + 1))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(layers, sims, "o-", color="#7C4DFF", linewidth=2, markersize=7)
    ax.fill_between(layers, sims, alpha=0.15, color="#7C4DFF")
    ax.set_xlabel("Transformer Layer", fontsize=12)
    ax.set_ylabel("Centroid Cosine Similarity\n(In-Domain ↔ OOD)", fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(layers)
    ax.set_title("Layer-wise Representation Similarity:\nIn-Domain vs. OOD",
                 fontsize=13, fontweight="bold")
    ax.grid(alpha=0.3)

    # Annotate the layer with minimum similarity (where shift is largest)
    min_layer = int(np.argmin(sims)) + 1
    ax.annotate(
        f"Max divergence\n(Layer {min_layer})",
        xy=(min_layer, sims[min_layer - 1]),
        xytext=(min_layer + 0.5, sims[min_layer - 1] - 0.06),
        arrowprops=dict(arrowstyle="->", color="red"),
        color="red", fontsize=9,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Layer-wise similarity plot saved → {save_path}")
    return sims


def run_embedding_analysis():
    print("\n[Phase 3E] Representation Space Analysis")

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model     = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.to(device)
    model.eval()

    num_layers = model.config.num_hidden_layers  # 12 for bert-base

    # ── DataLoaders ───────────────────────────────────────────────────────────
    _, eval_ds = load_sst2()
    ood_ds     = load_twitter_ood()
    eval_loader = DataLoader(eval_ds, batch_size=EVAL_BATCH_SIZE, shuffle=False)
    ood_loader  = DataLoader(ood_ds,  batch_size=EVAL_BATCH_SIZE, shuffle=False)

    # ── Extract embeddings ────────────────────────────────────────────────────
    print(f"  Extracting in-domain [CLS] embeddings (all {num_layers} layers) …")
    id_layer_embeds, id_labels = extract_cls_embeddings(model, eval_loader, device, num_layers)
    print(f"  Extracting OOD [CLS] embeddings …")
    ood_layer_embeds, ood_labels = extract_cls_embeddings(model, ood_loader, device, num_layers)

    # ── Load correctness flags ────────────────────────────────────────────────
    preds_df = pd.read_csv(os.path.join(METRICS_DIR, "predictions.csv"))
    id_correct  = preds_df[preds_df["split"] == "in_domain"]["correct"].values
    ood_correct = preds_df[preds_df["split"] == "out_of_domain"]["correct"].values

    # ── Combine for PCA / t-SNE (last layer) ─────────────────────────────────
    last_layer_all  = np.concatenate([id_layer_embeds[-1], ood_layer_embeds[-1]], axis=0)
    domain_flags    = np.array([1] * len(id_labels) + [0] * len(ood_labels))
    correct_flags   = np.concatenate([id_correct, ood_correct])

    pca_path  = os.path.join(PLOTS_DIR, "pca_embeddings.png")
    tsne_path = os.path.join(PLOTS_DIR, "tsne_embeddings.png")
    plot_pca_tsne(last_layer_all, domain_flags, correct_flags, pca_path, tsne_path)

    # ── Layer-wise similarity ─────────────────────────────────────────────────
    sims = plot_layerwise_similarity(
        id_layer_embeds, ood_layer_embeds,
        os.path.join(PLOTS_DIR, "layerwise_similarity.png"),
    )

    # ── Save metrics ──────────────────────────────────────────────────────────
    results = {
        "layerwise_cosine_similarity": sims,
        "max_divergence_layer": int(np.argmin(sims)) + 1,
    }
    out_path = os.path.join(METRICS_DIR, "embedding_analysis.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved → {out_path}")

    print(f"\n  Layer with maximum domain divergence: Layer {results['max_divergence_layer']}")
    print("Embedding analysis complete ✓")
    return results


if __name__ == "__main__":
    run_embedding_analysis()
