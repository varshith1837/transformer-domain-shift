"""
config.py
---------
Central configuration for the Transformer Domain Shift project.
All hyperparameters, paths, and dataset names live here so that
every other module imports from one single source of truth.
"""

import os

# ── Reproducibility ─────────────────────────────────────────────────────────
SEED = 42

# ── Model ────────────────────────────────────────────────────────────────────
MODEL_NAME = "bert-base-uncased"   # swap to "roberta-base" for comparison run
NUM_LABELS = 2
MAX_SEQ_LEN = 128

# ── Training ─────────────────────────────────────────────────────────────────
TRAIN_BATCH_SIZE = 16
EVAL_BATCH_SIZE  = 32
NUM_EPOCHS       = 3
LEARNING_RATE    = 2e-5
WARMUP_RATIO     = 0.06
WEIGHT_DECAY     = 0.01

# ── Datasets ─────────────────────────────────────────────────────────────────
# In-domain: SST-2 (Stanford Sentiment Treebank, HuggingFace glue/sst2)
IN_DOMAIN_DATASET  = ("glue", "sst2")
IN_DOMAIN_NAME     = "SST-2 (Movie Reviews)"

# Out-of-domain: TweetEval Sentiment (Twitter-based, HuggingFace tweet_eval)
# Labels: 0=negative, 1=neutral, 2=positive  -> we keep only 0 and 2, remap to 0/1
OOD_DATASET        = ("tweet_eval", "sentiment")
OOD_NAME           = "Twitter TweetEval Sentiment"
OOD_SAMPLE_SIZE    = 2_000   # subset; full test set is ~12k

# ── Label maps ───────────────────────────────────────────────────────────────
# SST-2: 0=negative, 1=positive
# Sentiment140: 0=negative, 4=positive  →  remapped to 0/1
ID2LABEL = {0: "negative", 1: "positive"}
LABEL2ID = {"negative": 0, "positive": 1}

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUTS_DIR  = os.path.join(ROOT_DIR, "outputs")
MODEL_DIR    = os.path.join(OUTPUTS_DIR, "model")
METRICS_DIR  = os.path.join(OUTPUTS_DIR, "metrics")
PLOTS_DIR    = os.path.join(OUTPUTS_DIR, "plots")

# Create output dirs if they don't exist
for _dir in [MODEL_DIR, METRICS_DIR, PLOTS_DIR]:
    os.makedirs(_dir, exist_ok=True)

# ── Error-analysis thresholds ────────────────────────────────────────────────
# Sentence-length buckets (in tokens, post-tokenisation)
LENGTH_BUCKETS = {"short": (0, 20), "medium": (20, 50), "long": (50, 9999)}

# Rare-token threshold: tokens in the bottom N% of training frequency
RARE_TOKEN_PERCENTILE = 5   # bottom 5 %

# High-entropy threshold for flagging ambiguous examples
ENTROPY_THRESHOLD = 0.65    # bits (max for binary = log2(2) = 1.0)

# Number of case-study examples to surface per analysis
N_CASE_STUDIES = 5
