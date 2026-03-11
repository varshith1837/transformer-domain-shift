# Error Analysis of Transformer-Based Models under Domain Shift

---

## 🔍 Project Overview

**Title:** Error Analysis of Transformer-Based Models under Domain Shift

**One-line idea:** Study what goes wrong when a pretrained Transformer (e.g., BERT/RoBERTa) is fine-tuned on one text domain and evaluated on another — and systematically explain *why* it fails.

**Core Theme:** Performance degradation under domain shift is well-known, but the *mechanisms* behind it are poorly understood. This project bridges that gap through structured error analysis and model interpretability.

---

## 🧠 Problem Statement

Transformer models are typically trained on large generic corpora (Wikipedia, BookCorpus, etc.), then fine-tuned on task-specific data. In real-world deployment, the test distribution often differs from the training distribution — this mismatch is called **Domain Shift**.

| Training Domain     | Testing Domain     |
|---------------------|--------------------|
| Movie reviews       | Tweets             |
| News articles       | Medical reports    |
| Product reviews     | Legal documents    |

**Core Research Questions:**
1. How much does performance degrade under domain shift, and which error types increase most?
2. Are certain linguistic properties (sentence length, rare tokens, label ambiguity) more responsible for failures?
3. Do internal model representations (attention, embeddings) reveal structural failure modes?

---

## 🎯 Scope & Datasets

### Recommended Dataset Pairs

| Task                  | In-Domain (Train)     | Out-of-Domain (Test)  |
|-----------------------|-----------------------|-----------------------|
| Sentiment Analysis    | SST-2 / IMDb          | Twitter Sentiment 140 |
| Named Entity Rec.     | CoNLL-2003 (news)     | MIT Restaurant/Movie  |
| Text Classification   | AG News               | 20 Newsgroups         |

> **Suggestion:** Restricting to **one primary task** (e.g., sentiment analysis) and **two dataset pairs** with clearly different domains keeps the project focused and deep rather than wide and shallow.

---

## 🧩 Methodology

### Phase 1 — Baseline Training & Evaluation

**Setup:**
- Pretrained model: `bert-base-uncased` or `roberta-base`
- Fine-tune on Domain A
- Evaluate on Domain A (in-domain) and Domain B (out-of-domain)

**Metrics:**

| Metric                    | Purpose                                           |
|---------------------------|---------------------------------------------------|
| Accuracy                  | Overall correctness                               |
| Macro F1                  | Handles class imbalance                           |
| ECE (Expected Calibration Error) | Measures confidence vs. correctness alignment |
| Confusion Matrix          | Reveals systematic label confusions              |

> **Key Finding to Expect:** Accuracy ↓, F1 ↓, but model confidence stays high — the model is *confidently wrong*, which is the most dangerous failure mode.

---

### Phase 2 — Structured Error Analysis

#### A. Sentence Length Analysis

- Bucket test samples: Short (≤20 tokens), Medium (20–50), Long (>50)
- Compare per-bucket accuracy across in-domain and out-of-domain
- **Hypothesis:** Long sentences see the steepest accuracy drop due to attention diffusion over long contexts

#### B. Rare Token Frequency Analysis

- Compute token frequency using training corpus vocabulary
- Tag test samples by proportion of rare/OOV tokens (e.g., bottom 5% by frequency)
- **Hypothesis:** Samples with high rare-token density fail more under domain shift due to vocabulary mismatch
- **Tool:** `transformers` tokenizer + frequency dictionary from training data

#### C. Label Ambiguity Analysis

- Use model prediction entropy as a proxy for ambiguity
- Compare entropy distributions: in-domain vs. out-of-domain
- Flag high-entropy, incorrect predictions for qualitative analysis
- **Example:** *"The movie was painfully slow, but visually stunning"* — subjective phrasing increases ambiguity

> **Suggested Addition:** Run a small human annotation study (even 50–100 samples) to get human agreement labels. Compare human confusion with model confusion — it strengthens your findings significantly.

---

### Phase 3 — Model Internals Analysis

#### D. Attention Map Analysis

- Extract attention weights from the final 2–3 transformer layers
- Compare attention heatmaps for:
  - Correct in-domain predictions
  - Incorrect out-of-domain predictions
- **Hypothesis:** Out-of-domain failures show diffuse, scattered attention vs. focused attention in correct cases
- **Tool:** `BertViz` library or custom `matplotlib` heatmaps

#### E. Representation Space Analysis

- Extract `[CLS]` token embeddings (final layer) for all test samples
- Visualize using PCA or t-SNE
- Color-code: in-domain vs. out-of-domain, correct vs. incorrect
- **Hypothesis:** In-domain samples form tighter, more separable clusters; out-of-domain samples overlap
- **Tool:** `sklearn.decomposition.PCA`, `sklearn.manifold.TSNE`, `matplotlib`/`seaborn`

> **Suggested Addition — Layer-wise Analysis:** Compute representation similarity (e.g., CKA or cosine similarity) across all 12 layers. This reveals at which layer domain shift "kicks in" — a novel and impressive finding for research-level work.

---

## 📊 Expected Results & Deliverables

### Quantitative Outputs

- Accuracy / F1 table: In-domain vs. Out-of-domain × model architecture
- Per-bucket accuracy breakdown (length, rarity, ambiguity)
- Calibration curves (reliability diagrams) for both domains
- Error type distribution (false positives, false negatives by class)

### Visualizations

- Attention heatmaps (correct vs. incorrect, in-domain vs. out-of-domain)
- t-SNE embedding plots with domain and correctness coloring
- Bar charts: error rates by sentence length and token rarity buckets
- Calibration curve overlays

### Qualitative Insights

- Case studies: 5–10 specific failure examples with attention + prediction analysis
- Typology of failure modes (length-induced, vocabulary-induced, ambiguity-induced)

---

## 🛠️ Implementation Stack

| Component             | Library/Tool                            |
|-----------------------|-----------------------------------------|
| Model training        | `transformers` (HuggingFace), `PyTorch` |
| Attention extraction  | `BertViz` or manual hook extraction     |
| Embedding extraction  | `transformers` hidden states            |
| Dimensionality reduction | `scikit-learn` PCA / t-SNE           |
| Calibration           | `netcal` or custom ECE implementation   |
| Visualization         | `matplotlib`, `seaborn`                 |
| Data processing       | `datasets` (HuggingFace), `pandas`      |

---

## 📋 Suggested Project Timeline

| Week | Milestone                                              |
|------|--------------------------------------------------------|
| 1    | Dataset selection, preprocessing, baseline fine-tuning |
| 2    | In-domain vs. out-of-domain evaluation, metric computation |
| 3    | Sentence length + rare token error analysis            |
| 4    | Attention map extraction and visualization             |
| 5    | Embedding (t-SNE/PCA) analysis                         |
| 6    | Write-up, case studies, final report                   |

---

## ⚠️ Suggested Improvements to Original Plan

1. **Narrow the scope early.** Choose one task + two domain pairs. Depth > breadth for a compelling analysis.

2. **Add a simple domain adaptation baseline.** Even a light method like DANN or continued pre-training on target domain unlabeled data gives a comparison point and strengthens the "so what" of your findings.

3. **Include human annotation for ambiguity.** Rather than relying solely on model entropy, having 50–100 human-labeled "hard" examples adds validity to the ambiguity analysis.

4. **Layer-wise representation similarity.** Analyzing at which transformer layer domain shift begins to manifest is a genuinely novel contribution that elevates the project from analysis to insight.

5. **Error correlation analysis.** Check if length, rarity, and ambiguity effects are independent or interact (e.g., long + rare-token sentences may be disproportionately worse). A simple interaction analysis strengthens the story.

6. **Model comparison.** Running both BERT and RoBERTa (trained on more data, no NSP objective) side-by-side costs little extra compute but makes the findings more generalizable.

---

## 🎓 Why This Project Matters

### For Interviews & Internships
- Demonstrates evaluation beyond accuracy
- Shows ability to analyze model behavior, not just run training scripts
- Exhibits research-engineering hybrid thinking

### For Research / Graduate Applications
- Aligns with: **Robust NLP**, **Domain Adaptation**, **Model Interpretability**
- Produces publishable-quality insights if executed rigorously
- Shows familiarity with both empirical evaluation and model introspection

---

*Last updated: February 2026*
