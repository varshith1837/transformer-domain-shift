"""
data_loader.py
--------------
Loads and preprocesses both datasets:
  - SST-2 (in-domain)  → HuggingFace `glue/sst2`
  - Twitter Sentiment140 (out-of-domain) → HuggingFace `sentiment140`

Returns tokenised HuggingFace Datasets and PyTorch DataLoaders.
"""

import random
import numpy as np
import torch
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader

from src.config import (
    MODEL_NAME, MAX_SEQ_LEN, TRAIN_BATCH_SIZE, EVAL_BATCH_SIZE,
    IN_DOMAIN_DATASET, OOD_DATASET, OOD_SAMPLE_SIZE, SEED,
)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ── Tokeniser (shared across all datasets) ───────────────────────────────────
_tokenizer = None

def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    return _tokenizer


# ── SST-2 ─────────────────────────────────────────────────────────────────────
def load_sst2():
    """
    Returns train / validation splits of SST-2 as tokenised HF Datasets.
    SST-2 labels: 0 = negative, 1 = positive.
    """
    tokenizer = get_tokenizer()
    raw = load_dataset(*IN_DOMAIN_DATASET)

    def tokenize(batch):
        return tokenizer(
            batch["sentence"],
            truncation=True,
            padding="max_length",
            max_length=MAX_SEQ_LEN,
        )

    tokenized = raw.map(tokenize, batched=True, desc="Tokenizing SST-2")
    tokenized = tokenized.rename_column("label", "labels")
    tokenized.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "token_type_ids", "labels"],
    )

    train_ds = tokenized["train"]
    eval_ds  = tokenized["validation"]  # SST-2 test is unlabelled; use validation
    return train_ds, eval_ds


# ── TweetEval Sentiment (Twitter OOD) ───────────────────────────────────────
def load_twitter_ood(sample_size: int = OOD_SAMPLE_SIZE, seed: int = SEED):
    """
    Returns a stratified subset of TweetEval Sentiment as a tokenised HF Dataset.
    Original labels: 0=negative, 1=neutral, 2=positive.
    We drop neutral (1) and remap: 0 -> 0 (negative), 2 -> 1 (positive).
    """
    from datasets import concatenate_datasets
    tokenizer = get_tokenizer()
    raw = load_dataset(*OOD_DATASET)  # tweet_eval / sentiment

    # Use test split if available, else train
    split = "test" if "test" in raw else "train"
    all_data = raw[split]

    # Keep only negative (0) and positive (2); drop neutral (1)
    all_data = all_data.filter(lambda x: x["label"] in (0, 2))

    # Remap labels: 0 -> 0, 2 -> 1
    def remap(batch):
        batch["labels"] = [0 if l == 0 else 1 for l in batch["label"]]
        return batch

    all_data = all_data.map(remap, batched=True, desc="Remapping TweetEval labels")

    # Stratified sample: equal pos/neg
    half = min(sample_size // 2, len(all_data) // 2)
    neg = all_data.filter(lambda x: x["labels"] == 0).shuffle(seed=seed).select(range(half))
    pos = all_data.filter(lambda x: x["labels"] == 1).shuffle(seed=seed).select(range(half))
    subset = concatenate_datasets([neg, pos]).shuffle(seed=seed)

    # Tokenize using the 'text' column
    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_SEQ_LEN,
        )

    tokenized = subset.map(tokenize, batched=True, desc="Tokenizing Twitter OOD")
    tokenized.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "token_type_ids", "labels"],
    )
    return tokenized


# ── DataLoaders ───────────────────────────────────────────────────────────────
def get_dataloaders():
    """
    Convenience function that returns all three DataLoaders used in the project.

    Returns
    -------
    train_loader  : SST-2 training set
    eval_loader   : SST-2 validation set (in-domain eval)
    ood_loader    : Twitter Sentiment140 subset (out-of-domain eval)
    """
    set_seed()
    train_ds, eval_ds = load_sst2()
    ood_ds            = load_twitter_ood()

    train_loader = DataLoader(train_ds, batch_size=TRAIN_BATCH_SIZE, shuffle=True)
    eval_loader  = DataLoader(eval_ds,  batch_size=EVAL_BATCH_SIZE,  shuffle=False)
    ood_loader   = DataLoader(ood_ds,   batch_size=EVAL_BATCH_SIZE,  shuffle=False)

    return train_loader, eval_loader, ood_loader


# ── Utility: raw text for analysis modules ────────────────────────────────────
def get_raw_texts_and_labels():
    """
    Returns raw (un-tokenised) text + label lists for both eval sets.
    Used by error-analysis modules that need string-level features.

    Returns
    -------
    dict with keys: 'id_texts', 'id_labels', 'ood_texts', 'ood_labels'
    """
    raw_id  = load_dataset(*IN_DOMAIN_DATASET)["validation"]
    id_texts  = raw_id["sentence"]
    id_labels = raw_id["label"]

    from datasets import concatenate_datasets
    ood_raw = load_dataset(*OOD_DATASET)
    split = "test" if "test" in ood_raw else "train"
    ood_raw = ood_raw[split]
    ood_raw = ood_raw.filter(lambda x: x["label"] in (0, 2))
    half = min(OOD_SAMPLE_SIZE // 2, len(ood_raw) // 2)
    neg = ood_raw.filter(lambda x: x["label"] == 0).shuffle(seed=SEED).select(range(half))
    pos = ood_raw.filter(lambda x: x["label"] == 2).shuffle(seed=SEED).select(range(half))
    ood_subset = concatenate_datasets([neg, pos]).shuffle(seed=SEED)

    ood_texts  = ood_subset["text"]
    ood_labels = [0 if l == 0 else 1 for l in ood_subset["label"]]

    return {
        "id_texts":   id_texts,
        "id_labels":  id_labels,
        "ood_texts":  ood_texts,
        "ood_labels": ood_labels,
    }


if __name__ == "__main__":
    print("Loading datasets …")
    train_loader, eval_loader, ood_loader = get_dataloaders()
    print(f"  SST-2 train batches : {len(train_loader)}")
    print(f"  SST-2 eval  batches : {len(eval_loader)}")
    print(f"  Twitter OOD batches : {len(ood_loader)}")
    print("Data loading complete ✓")
