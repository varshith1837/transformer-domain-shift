"""
train.py
--------
Fine-tunes bert-base-uncased on SST-2 using the HuggingFace Trainer API.

Usage
-----
    python -m src.train           # full run
    python -m src.train --debug   # 200 samples, 1 epoch (quick smoke-test)

The trained model is saved to outputs/model/.
"""

import argparse
import os
import json

import torch
import numpy as np
from transformers import (
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from sklearn.metrics import accuracy_score, f1_score

from src.config import (
    MODEL_NAME, NUM_LABELS, NUM_EPOCHS, LEARNING_RATE, WARMUP_RATIO,
    WEIGHT_DECAY, TRAIN_BATCH_SIZE, EVAL_BATCH_SIZE, SEED, MODEL_DIR, METRICS_DIR,
    ID2LABEL, LABEL2ID,
)
from src.data_loader import load_sst2, set_seed


# ── Metrics function for Trainer ─────────────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }


# ── Main training function ────────────────────────────────────────────────────
def train(debug: bool = False):
    set_seed(SEED)

    print(f"\n{'='*60}")
    print(f"  Fine-tuning: {MODEL_NAME}")
    print(f"  Epochs: {1 if debug else NUM_EPOCHS}  |  Debug mode: {debug}")
    print(f"{'='*60}\n")

    # Load data
    train_ds, eval_ds = load_sst2()

    if debug:
        train_ds = train_ds.select(range(200))
        eval_ds  = eval_ds.select(range(50))

    # Load model
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir=MODEL_DIR,
        num_train_epochs=1 if debug else NUM_EPOCHS,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        seed=SEED,
        logging_steps=50,
        report_to="none",
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    # Train
    train_result = trainer.train()

    # Save model + tokenizer
    trainer.save_model(MODEL_DIR)
    from transformers import AutoTokenizer
    AutoTokenizer.from_pretrained(MODEL_NAME).save_pretrained(MODEL_DIR)

    # Save training metrics
    metrics = train_result.metrics
    metrics_path = os.path.join(METRICS_DIR, "train_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nTraining complete. Model saved to: {MODEL_DIR}")
    print(f"Training metrics saved to: {metrics_path}")
    print(f"  Train loss : {metrics.get('train_loss', 'N/A'):.4f}")

    return trainer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune BERT on SST-2")
    parser.add_argument("--debug", action="store_true",
                        help="Quick smoke-test with 200 samples / 1 epoch")
    args = parser.parse_args()
    train(debug=args.debug)
