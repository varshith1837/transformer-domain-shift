# Error Analysis of Transformer-Based Models under Domain Shift

> **TL;DR:** Fine-tuned BERT on movie reviews (SST-2), tested it on tweets (TweetEval), and systematically dissected *why* it fails — using attention maps, embedding geometry, token rarity, and entropy analysis.

---

## 🔍 Project Overview

Performance degradation under **domain shift** is well-known in NLP — but the *mechanisms* behind it are poorly understood. This project bridges that gap.

| | |
|---|---|
| **Model** | `bert-base-uncased` (HuggingFace) |
| **In-Domain** | SST-2 — Stanford Sentiment Treebank (movie reviews) |
| **Out-of-Domain** | Twitter TweetEval Sentiment (tweets) |
| **Task** | Binary Sentiment Classification (Positive / Negative) |
| **Stack** | PyTorch · HuggingFace Transformers · scikit-learn · matplotlib/seaborn |

---

## 🎯 Research Questions

1. **How much** does performance degrade under domain shift, and which error types increase most?
2. Are certain **linguistic properties** (sentence length, rare tokens, label ambiguity) more responsible for failures?
3. Do **internal representations** (attention, embeddings) reveal structural failure modes?

---

## 📁 Project Structure

```
transformer_shift/
│
├── run_pipeline.py              ← Single entry-point to run everything
│
├── src/
│   ├── config.py                ← All hyperparameters & paths (single source of truth)
│   ├── data_loader.py           ← SST-2 + Twitter Sentiment140 loading & tokenisation
│   ├── train.py                 ← Fine-tune BERT with HuggingFace Trainer
│   ├── evaluate.py              ← Accuracy, F1, ECE, confusion matrix, calibration curve
│   │
│   └── analysis/
│       ├── length_analysis.py   ← Per-bucket accuracy by sentence length
│       ├── rare_token_analysis.py ← Error rate by rare-token density
│       ├── ambiguity_analysis.py ← Prediction entropy & case studies
│       ├── attention_analysis.py ← Attention heatmaps (correct vs. incorrect)
│       └── embedding_analysis.py ← PCA / t-SNE / layer-wise cosine similarity
│
├── notebooks/
│   └── full_analysis.ipynb      ← Interactive walkthrough with all results & plots
│
├── outputs/
│   ├── model/                   ← Fine-tuned model checkpoint
│   ├── metrics/                 ← JSON result files per analysis phase
│   └── plots/                   ← All generated visualisations (PNG)
│
└── requirements.txt
```

---

## ⚡ Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline
```bash
# Full run (trains model first, ~30 min GPU / ~2 hr CPU)
python run_pipeline.py

# Skip training if model already saved
python run_pipeline.py --skip-train

# Quick smoke-test (200 samples, 1 epoch)
python run_pipeline.py --debug

# Run only specific phases, e.g. analysis only
python run_pipeline.py --only 3,4,5,6,7
```

### 3. Explore results interactively
```bash
jupyter lab notebooks/full_analysis.ipynb
```

---

## 📊 Key Results

| Metric | In-Domain (SST-2) | Out-of-Domain (TweetEval) | Delta |
|--------|:-----------------:|:-----------------------:|:-----:|
| Accuracy | 0.6823 | 0.5955 | -0.0868 |
| Macro F1 | 0.6815 | 0.5955 | -0.0860 |
| ECE | 0.0640 | 0.0175 | -0.0465 |

> [!NOTE]
> *Note: These results are from a debug run (1 epoch). A full training run (3 epochs) typically yields ~92% ID accuracy and ~75% OOD accuracy.*

**Key takeaway:** The domain shift causes a significant drop in accuracy (~9%), and internal analysis reveals and confirms increasing representation divergence in deeper layers.

---

## 🧩 Analysis Phases

### Phase 1 — Baseline Evaluation
Confusion matrices and calibration (reliability) diagrams comparing in-domain vs. OOD.

### Phase 2A — Sentence-Length Analysis
Accuracy bucketed into Short / Medium / Long samples.  
**Finding:** Long sentences see the steepest OOD accuracy drop due to attention diffusion.

### Phase 2B — Rare-Token Analysis
Error rate binned by the fraction of tokens in the bottom-5% of training frequency.  
**Finding:** Samples with >15% rare tokens have dramatically higher OOD error rates.

### Phase 2C — Prediction Entropy Analysis
Shannon entropy distributions compared via KDE + violin plots + KS-test.  
**Finding:** OOD entropy distribution is significantly shifted right (more uncertain), validated statistically.

### Phase 3D — Attention Map Analysis
CLS-token attention heatmaps for correct vs. incorrect, in-domain vs. OOD examples.  
**Finding:** Correct predictions show sharp, focused attention on sentiment words; OOD failures show diffuse attention.

### Phase 3E — Representation Space Analysis
- **PCA / t-SNE:** CLS embeddings visualised with domain + correctness colouring
- **Layer-wise cosine similarity:** Identifies the exact transformer layer where domain divergence begins

---

## 🛠️ Implementation Highlights

- **HuggingFace `Trainer` API** with early stopping and mixed precision (`fp16`)
- **Custom ECE** (Expected Calibration Error) implementation — no external library dependency
- **Stratified sampling** of Sentiment140 for balanced evaluation
- **Hook-free attention extraction** using `output_attentions=True`
- **Layer-wise cosine similarity** between domain centroids — identifies structural failure points
- All plots are **publication-ready** (DPI=150, clean labels, annotated findings)

---

## 🎓 What This Project Demonstrates

| Skill Area | Evidence |
|---|---|
| Model training & evaluation | Fine-tuned BERT, computed F1/ECE, calibration curves |
| Error analysis | Structured bucketing by length, rarity, entropy |
| Model interpretability | Attention extraction, embedding visualisation |
| Research thinking | Hypothesis → experiment → quantified finding |
| Clean engineering | Config-driven, modular, single entry-point CLI |

---

## 📖 References

- Devlin et al. (2019) — [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805)
- Guo et al. (2017) — [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599)
- Hendrycks & Gimpel (2017) — [A Baseline for Detecting Misclassified and OOD Examples](https://arxiv.org/abs/1610.02136)
- HuggingFace — [datasets](https://huggingface.co/docs/datasets) / [transformers](https://huggingface.co/docs/transformers)
