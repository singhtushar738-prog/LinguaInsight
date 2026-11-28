<div align="center">

# LinguaInsight — Multilingual Review Sentiment Analysis System
### Cross-Lingual NLP Engineering: Fine-Tuned XLM-RoBERTa, TF-IDF Baselines, Hinglish Code-Mixing & Interactive Analytics

[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://linguainsight.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x%20%7C%20CUDA-EE4C2C.svg?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-XLM--RoBERTa-FFD21E.svg?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-TF--IDF%20%7C%20LR%20%26%20SVM-F7931E.svg?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](LICENSE)

<p align="center">
  <b>An end-to-end multilingual Natural Language Processing & sentiment intelligence platform spanning 10 language groups — including Hindi-English code-mixed text (Hinglish).</b><br>
  Covering multi-corpus curation (28,152 reviews), script-aware preprocessing, hybrid language identification, classical TF-IDF baselines, fine-tuned XLM-RoBERTa, formal attribution explainability, quantitative error analysis, and a 7-page Streamlit analytics workspace.
</p>

<p align="center">
  <a href="https://linguainsight.streamlit.app" target="_blank">
    <img src="https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit Live Demo">
  </a>
</p>

---

</div>

## Executive Summary

Global e-commerce and consumer platforms receive reviews across diverse writing systems, scripts, and informal dialects — including code-mixed Hindi-English (*"Product bahut accha hai, quality is amazing!"*). English-only classifiers fail outright on these inputs, while routing reviews through machine translation introduces semantic drift, domain distortion, and recurring API costs.

Developed as the **MCA AI & ML Semester III Capstone Project** for **Language Technologies and Text Intelligence (Course Code: ETMMTI303)** at **K.R. Mangalam University**, **LinguaInsight** classifies customer reviews directly in their **native language** into **positive**, **negative**, or **neutral** sentiment without translation. Every component — from zero-leakage corpus construction across 5 genuine public datasets to classical vs. transformer benchmarking, token-level explainability, cue-driven error auditing, and automated regression testing (**63 pytest checks**) — is fully reproducible and honestly evaluated on a shared **4,223-review held-out test split**.

Across all 10 language groups, our **fine-tuned `xlm-roberta-base`** classifier achieves **77.22% accuracy** and **0.7278 Macro-F1**, outperforming the shared **TF-IDF + Logistic Regression** baseline by **+6.20 percentage points Macro-F1** (+11.2 pts on Japanese, +9.7 pts on English) and the zero-shot pretrained `cardiffnlp/twitter-xlm-roberta-base-sentiment` model by **+13.75 percentage points Macro-F1**.

---

## System Architecture & End-to-End Pipeline

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                       LINGUAINSIGHT MULTILINGUAL NLP ARCHITECTURE                      │
└────────────────────────────────────────────────────────────────────────────────────────┘
                                            │
                                            ▼
                   ┌─────────────────────────────────────────────────┐
                   │   5 Public Corpora (28,152 Clean Reviews)       │
                   │   MARC (en,de,es,fr,ja,zh) · B2W (pt)           │
                   │   IndicSentiment (hi) · Yelp-IT (it)            │
                   │   SentiMix SemEval-2020 (hi-en Hinglish)        │
                   └─────────────────────────────────────────────────┘
                                            │
                                            ▼
                   ┌─────────────────────────────────────────────────┐
                   │   Leakage-Free Stratified Pipeline              │
                   │   NFC Norm · Dedup · Conflict Removal           │
                   │   Stratified Split (70% / 15% / 15%, seed=42)   │
                   └─────────────────────────────────────────────────┘
                                            │
                ┌───────────────────────────┼───────────────────────────┐
                ▼                           ▼                           ▼
   ┌─────────────────────────┐ ┌─────────────────────────┐ ┌─────────────────────────┐
   │  Hybrid Language ID     │ │   Classical Pipeline    │ │  Transformer Pipeline   │
   │  langdetect (55 langs)  │ │   NFKC · Case-fold      │ │  NFC · Case/Emoji Kept  │
   │  + Unicode Script Map   │ │   CJK Char Split        │ │  XLM-R SentencePiece    │
   │  + SentiMix Hinglish    │ │   Word (1-2) + Char     │ │  (250k vocab, L=160,    │
   │    Lexicon (1,565 terms)│ │   (2-5) TF-IDF Union    │ │   sliding stride=32)    │
   └─────────────────────────┘ └─────────────────────────┘ └─────────────────────────┘
                │                           │                           │
                │              ┌────────────┴────────────┐              │
                │              ▼                         ▼              ▼
                │   ┌────────────────────┐    ┌──────────────────┐  ┌────────────────────┐
                │   │ Shared & Per-Lang  │    │ Calibrated       │  │ Fine-Tuned XLM-R   │
                │   │ Logistic Regression│    │ Linear SVM       │  │ (85.6M trainable)  │
                │   │ (Exact Attribution)│    │ (Sigmoid 3-fold) │  │ + Occlusion XAI    │
                │   └────────────────────┘    └──────────────────┘  └────────────────────┘
                │              │                         │              │
                └──────────────┴─────────────────────────┴──────────────┘
                                            │
                                            ▼
                   ┌─────────────────────────────────────────────────┐
                   │   Unified Prediction, Evaluation & Audit API    │
                   │   Confidence · Explanations · Per-Lang Metrics  │
                   │   Linguistic Cue Error Analysis & Disagreements │
                   └─────────────────────────────────────────────────┘
                                            │
                                            ▼
                   ┌─────────────────────────────────────────────────┐
                   │   Interactive 7-Page Streamlit Workspace        │
                   │   Single · Bulk CSV · EDA · Eval · Errors · Comp│
                   └─────────────────────────────────────────────────┘
```

---

## Mathematical Foundations & Explainability Formulations

### 1. Dual-Granularity TF-IDF & Exact Linear Feature Attribution
Classical models concatenate sublinear word n-grams ($1\text{–}2$) and word-boundary character n-grams (`char_wb`, $2\text{–}5$) via a `FeatureUnion` ($\mathbf{x} \in \mathbb{R}^{231,775}$: 112,811 word + 118,964 character features). Sub-word character n-grams share morphological roots across related languages (*excel-* in *excellent / excelente / eccellente*) and handle noisy Hinglish spelling variants (*nahi / nhi / nahin*).

For a linear classifier with class weight vector $\mathbf{w}_c$ and intercept $b_c$, the decision score decomposes **exactly** into per-feature contributions:

$$s_c(\mathbf{x}) = \sum_{i=1}^{V} \underbrace{w_{c,i} \cdot x_i}_{\phi_{c,i}\text{ (exact attribution)}} + b_c$$

Unit tests (`tests/test_classical_model.py`) mathematically verify that $\sum_i \phi_{c,i} + b_c = s_c(\mathbf{x})$ for every explained prediction.

### 2. Class-Balanced Fine-Tuning & Chunked XLM-RoBERTa Inference
Because neutral reviews represent a minority class ($19.3\%$ overall; $0\%$ in Hindi), fine-tuning optimizes a **class-weighted cross-entropy objective** over the 3-class head:

$$\mathcal{L}(\theta) = -\frac{1}{N} \sum_{n=1}^{N} \alpha_{y_n} \log \left( \frac{\exp(z_{n, y_n})}{\sum_{c \in \{\text{neg, neu, pos}\}} \exp(z_{n, c})} \right), \quad \alpha_c = \frac{N}{C \cdot N_c}$$

To operate within a **4 GB VRAM** envelope without sacrificing cross-lingual representation quality, the 192M-parameter SentencePiece embedding table is frozen while all **85.6M Transformer encoder and classification head parameters** are trained (`AdamW`, $\text{lr}=3\times 10^{-5}$, weight decay $0.01$, $10\%$ linear warm-up, FP16 mixed precision, gradient clip $1.0$). Reviews exceeding $L = 160$ tokens are evaluated using overlapping sliding windows (stride $32$) with probability averaging across windows:

$$P(y = c \mid x) = \frac{1}{M} \sum_{m=1}^{M} P_\theta(y = c \mid w_m)$$

### 3. Faithfulness-First Occlusion Explainability (Transformers)
Rather than presenting raw self-attention weights — which do not reliably reflect causal feature importance — transformer explanations measure exact probability drops under **leave-one-word-out occlusion** (character-level for Chinese/Japanese):

$$\Delta P_c(t_j) = P_\theta(y = c \mid x) - P_\theta(y = c \mid x_{\setminus j})$$

Positive $\Delta P_c(t_j)$ highlights tokens supporting the predicted polarity (green); negative values highlight opposing tokens (red).

---

## 📊 Visual Evaluation & Exploratory Gallery

Empirical performance benchmarks, confusion matrices, and corpus distributions generated directly from the held-out test evaluation (`reports/evaluation_results/` & `reports/figures/`):

<table width="100%">
  <thead>
    <tr>
      <th width="50%" align="center"><b>Overall Model Benchmark (4,223 Test Reviews)</b></th>
      <th width="50%" align="center"><b>Per-Language Macro-F1 Across 10 Language Groups</b></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">
        <img src="reports/evaluation_results/model_comparison.png" alt="Model Comparison on Test Set" width="98%"><br>
        <sub><em>Fine-tuned XLM-RoBERTa outperforms all classical baselines and zero-shot pretrained XLM-R across every metric.</em></sub>
      </td>
      <td align="center">
        <img src="reports/evaluation_results/per_language_f1.png" alt="Per-Language Macro F1 Benchmark" width="98%"><br>
        <sub><em>XLM-R fine-tuned leads in 9 of 10 language groups, with largest gains on Japanese (+0.112) and English (+0.097).</em></sub>
      </td>
    </tr>
    <tr>
      <th width="50%" align="center"><b>Confusion Matrix: Fine-Tuned XLM-RoBERTa</b></th>
      <th width="50%" align="center"><b>Confusion Matrix: TF-IDF + Logistic Regression</b></th>
    </tr>
    <tr>
      <td align="center">
        <img src="reports/evaluation_results/confusion_matrix_xlmr_finetuned.png" alt="XLM-RoBERTa Fine-Tuned Confusion Matrix" width="76%"><br>
        <sub><em>Strong separation on Positive (86%) and Negative (79%), with most errors concentrated along the Neutral boundary.</em></sub>
      </td>
      <td align="center">
        <img src="reports/evaluation_results/confusion_matrix_tfidf_logreg.png" alt="TF-IDF Logistic Regression Confusion Matrix" width="76%"><br>
        <sub><em>Fast linear baseline (1.3 ms/review) achieving 78% Positive and 74% Negative recall with exact feature attribution.</em></sub>
      </td>
    </tr>
    <tr>
      <th width="50%" align="center"><b>Multilingual Sentiment Distribution by Language</b></th>
      <th width="50%" align="center"><b>Review Character Length Distribution</b></th>
    </tr>
    <tr>
      <td align="center">
        <img src="reports/figures/sentiment_by_language.png" alt="Sentiment Distribution by Language" width="98%"><br>
        <sub><em>Stratified 28,152-review corpus illustrating domain skew (Italian/Portuguese positive-heavy; Hindi binary).</em></sub>
      </td>
      <td align="center">
        <img src="reports/figures/review_length_distribution.png" alt="Review Length Distribution" width="98%"><br>
        <sub><em>Median review length is 133 characters; 95% of training reviews fit within the 160-token XLM-R window.</em></sub>
      </td>
    </tr>
  </tbody>
</table>

---

## Comparative Empirical Benchmarks

All metrics below are measured via `python -m src.evaluation` on the identical **4,223-review held-out test split** and persisted in `reports/evaluation_results/`.

### 1. Overall Test-Set Performance

| Model Architecture | In-Domain Trained | Accuracy | Precision (Macro) | Recall (Macro) | **Macro-F1** | Weighted-F1 | Training Time | Inference Latency |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF + Logistic Regression (Shared) | Yes | 0.7102 | 0.6653 | 0.6683 | 0.6658 | 0.7152 | 32 s (CPU) | 1.3 ms/review |
| TF-IDF + Linear SVM (Calibrated) | Yes | 0.6709 | 0.6120 | 0.6147 | 0.6106 | 0.6672 | 16 s (CPU) | 1.3 ms/review |
| TF-IDF + Logistic Regression (Per-Language) | Yes | 0.7175 | 0.6650 | 0.6655 | 0.6650 | 0.7171 | 62 s (CPU) | 1.7 ms/review |
| **XLM-RoBERTa Base (Fine-Tuned)** | **Yes** | **0.7722** | **0.7271** | **0.7303** | **0.7278** | **0.7767** | 34 min (GPU)* | 13.8 ms/review (GPU) |
| XLM-R Sentiment Pretrained (`cardiffnlp`) | No | 0.7023 | 0.6037 | 0.6081 | 0.5903 | 0.6747 | — | 11.6 ms/review (GPU) |

<sub>*2,051 s total measured across 4 epochs; uncontended epochs run ~334–370 s each (~23 min total on RTX 3050 4 GB).</sub>

### 2. Per-Class F1 Breakdown (Test Set)

| Model | Negative F1 | Neutral F1 | Positive F1 | Key Diagnostic Observation |
|:---|---:|---:|---:|:---|
| TF-IDF + LR (Shared) | 0.737 | 0.448 | 0.813 | Strong CPU baseline; balanced weights preserve neutral recall. |
| TF-IDF + Linear SVM (Calibrated) | 0.740 | 0.344 | 0.748 | Sigmoid calibration dampens neutral recall (0.33) even with balanced sample weights. |
| TF-IDF + LR (Per-Language) | 0.747 | 0.433 | 0.815 | Gains on high-volume languages (+0.037 on `pt`) offset by smaller per-language pools. |
| **XLM-R Fine-Tuned** | **0.801** | **0.511** | **0.871** | Highest F1 on every single sentiment class (+0.063 Neutral F1 over TF-IDF + LR). |
| XLM-R Pretrained (`cardiffnlp`) | 0.742 | 0.207 | 0.822 | Trained on tweets; rarely predicts neutral on 3-star product reviews (0.15 recall). |

### 3. Language-Wise Macro-F1 Benchmark (Test Set)

| Language | Test $n$ | TF-IDF + LR | TF-IDF + LR (Per-Lang) | TF-IDF + SVM | **XLM-R Fine-Tuned** | XLM-R Pretrained | Gain over Shared LR |
|:---|---:|---:|---:|---:|---:|---:|---:|
| English (`en`) | 450 | 0.655 | 0.650 | 0.585 | **0.752** | 0.577 | **+0.097** |
| German (`de`) | 450 | 0.667 | 0.682 | 0.619 | **0.737** | 0.558 | **+0.070** |
| Spanish (`es`) | 450 | 0.678 | 0.674 | 0.531 | **0.735** | 0.642 | **+0.057** |
| French (`fr`) | 450 | 0.683 | 0.695 | 0.588 | **0.763** | 0.555 | **+0.080** |
| Italian (`it`) | 450 | 0.649 | 0.676 | 0.534 | **0.733** | 0.523 | **+0.084** |
| Portuguese (`pt`) | 450 | 0.689 | 0.726 | 0.597 | **0.777** | 0.649 | **+0.088** |
| Hindi (`hi`) | 173 | 0.925 | 0.919 | **0.936** | 0.925 | 0.823 | 0.000 |
| Japanese (`ja`) | 450 | 0.580 | 0.592 | 0.458 | **0.693** | 0.633 | **+0.113** |
| Chinese (`zh`) | 450 | 0.594 | 0.613 | 0.474 | **0.662** | 0.533 | **+0.068** |
| Hinglish (`hi-en`) | 450 | 0.545 | 0.571 | 0.581 | **0.595** | 0.532 | **+0.050** |

**Key Empirical Takeaways:**
- **Cross-Lingual Transfer & Subword Advantage**: Fine-tuned XLM-R wins in **9 of 10** language groups, delivering its steepest jump on **Japanese (+0.113)** and **Chinese (+0.068)** where unsegmented CJK scripts challenge character n-gram TF-IDF.
- **Binary Clarity in Hindi**: On `hi` (binary Positive/Negative without neutral ambiguity), linear models match or slightly edge XLM-R (SVM **0.936**, LR & XLM-R **0.925**).
- **Code-Mixed Complexity**: **Hinglish (`hi-en`)** remains the most difficult group across every model (best **0.595**) due to noisy Twitter syntax, inconsistent romanization, and ambiguous neutral commentary.

### 4. Training Dynamics & Hyperparameter Selection

| XLM-R Epoch | Train Loss | Val Loss | Val Accuracy | Val Macro-F1 | End-of-Epoch LR | Checkpoint Status |
|---:|---:|---:|---:|---:|---:|:---|
| 1 | 0.801 | 0.740 | 0.757 | 0.684 | $2.5\times 10^{-5}$ | Saved |
| 2 | 0.625 | 0.654 | 0.740 | 0.707 | $1.7\times 10^{-5}$ | Saved (lowest val loss) |
| **3** | **0.494** | **0.708** | **0.759** | **0.719** | **$8.3\times 10^{-6}$** | **Best Checkpoint Retained** |
| 4 | 0.380 | 0.835 | 0.758 | 0.715 | $0.0$ | Early stopping triggered |

- **Classical Validation Selection (Zero Test Leakage)**:
  - **TF-IDF + LR**: `C` grid `{0.1: 0.640, 0.25: 0.652, 0.5: 0.660, 1.0: 0.654, 2.0: 0.651}` $\to$ selected **`C = 0.5`** (231,775 total features).
  - **TF-IDF + SVM**: `C` grid `{0.02: 0.560, 0.05: 0.600, 0.1: 0.605, 0.3: 0.594, 1.0: 0.581}` $\to$ selected **`C = 0.1`**.

### 5. Hybrid Language Detection Evaluation (Test Split)

Combining `langdetect` (55 languages, deterministic seed), Unicode script profiling (Devanagari + Latin $\ge 15\%$ code-mix trigger), and a **1,565-term Hinglish lexicon** (1,155 romanized Hindi + 410 English terms learned strictly from held-out SentiMix token annotations; **95.7%** token accuracy on 39.5% coverage):

| Language Group | Test Accuracy | Primary Confusion Pattern |
|:---|---:|:---|
| German, Hindi, Italian, Japanese | **100.0%** | None |
| English, French | **99.3%** | 3 edge-case reviews each (`ro/de/hi-en` or `en`) |
| Spanish, Portuguese | **98.0%** | Mutual Romance overlap (`pt` / `it` / `ca`) |
| Chinese | **96.2%** | Short reviews confused with Korean (`ko`: 17) |
| Hinglish (`hi-en`) | **71.8%** | `en` (112) — many SentiMix tweets are predominantly English |
| **Overall (4,223 Reviews)** | **96.0%** | **Only 1 English review falsely flagged as Hinglish** |

---

## Multilingual Corpus & Dual-Pipeline Preprocessing

### 1. Corpus Sources, Cleaning & Stratified Splits

Every record retains `review_id`, `language`, `source`, `source_split`, `original_label`, and derived `sentiment`. After Unicode NFC normalization, HTML stripping, invalid-label removal, deduplication (removing conflicting-label duplicates entirely: B2W 460, SentiMix 93, `zh` 2), and stratified capping ($\le 3,000$/language), the final corpus contains **28,152 reviews** split **70% / 15% / 15%** (Train 19,706 · Val 4,223 · Test 4,223) stratified by `language × sentiment` with verified zero ID/text overlap.

| Language | Code | Source & License | Domain | Negative | Neutral | Positive | Total | Median Chars |
|:---|:---:|:---|:---|---:|---:|---:|---:|---:|
| English | `en` | [MARC](https://huggingface.co/datasets/mteb/amazon_reviews_multi) (Non-commercial research) | Amazon products | 1,200 | 600 | 1,200 | 3,000 | 158 |
| German | `de` | MARC (Non-commercial research) | Amazon products | 1,200 | 600 | 1,200 | 3,000 | 179 |
| Spanish | `es` | MARC (Non-commercial research) | Amazon products | 1,200 | 600 | 1,200 | 3,000 | 141 |
| French | `fr` | MARC (Non-commercial research) | Amazon products | 1,200 | 600 | 1,200 | 3,000 | 143 |
| Japanese | `ja` | MARC (Non-commercial research) | Amazon products | 1,200 | 600 | 1,200 | 3,000 | 82 |
| Chinese | `zh` | MARC (Non-commercial research) | Amazon products | 1,200 | 600 | 1,200 | 3,000 | 45 |
| Portuguese | `pt` | [B2W-Reviews01](https://github.com/americanas-tech/b2w-reviews01) (CC BY-NC-SA 4.0) | Brazilian e-commerce | 790 | 373 | 1,837 | 3,000 | 112 |
| Italian | `it` | [Italian Yelp](https://huggingface.co/datasets/yeniguno/italian-yelp-reviews-dataset) (Yelp terms) | Restaurants | 605 | 326 | 2,069 | 3,000 | 422 |
| Hinglish | `hi-en` | [SentiMix SemEval-2020](https://huggingface.co/datasets/RTT1/SentiMix) (Research) | Twitter (code-mixed) | 881 | 1,130 | 989 | 3,000 | 119 |
| Hindi | `hi` | [IndicSentiment](https://huggingface.co/datasets/ai4bharat/IndicSentiment) (CC0 1.0) | Products & services | 572 | 0 | 580 | 1,152 | 125 |
| **Total** | **10** | **5 Public Sources** | **Multi-domain** | **10,048** | **5,429** | **12,675** | **28,152** | **133** |

<sub>Star ratings (MARC, B2W) map 1–2★ $\to$ Negative, 3★ $\to$ Neutral, 4–5★ $\to$ Positive. IndicSentiment Hindi contains no neutral reviews in the released files.</sub>

### 2. Language-Aware Dual Preprocessing (`src/preprocessing.py`)

| Processing Step | Classical Pipeline (`preprocess_for_classical`) | Transformer Pipeline (`preprocess_for_transformer`) |
|:---|:---|:---|
| **Unicode Normalization** | NFKC (folds full-width CJK `ＡＢＣ` / `！`) | NFC (preserves canonical glyphs) |
| **URLs / Emails / Mentions** | Normalized to `httpurl` / `emailaddr` / `@user` | Normalized to `http` / `email` / `@user` |
| **Casing, Numbers & Punctuation** | Case-folded (`casefold`), numbers $\to$ `0`, elongation collapsed (`sooooo` $\to$ `soo`) | **Preserved** (sentiment cues for SentencePiece) |
| **CJK & Indic Handling** | Space-separated CJK characters; custom Unicode `WORD_PATTERN` preserving Devanagari vowel marks (`Mc`/`Mn`) | Raw script passed directly to XLM-R SentencePiece |
| **Stop Words & Translation** | **Not removed** (retains negations: *not, nicht, pas, no, nahi*) · **Zero translation** | **Not removed** · **Zero translation** |

---

## Quantitative Error Analysis & Limitations

Auditing all **962 errors (22.8%)** made by fine-tuned XLM-RoBERTa on the 4,223 test reviews reveals that **88.8% of errors involve the neutral boundary** (only 11.2% are direct positive $\leftrightarrow$ negative inversions: 56 neg$\to$pos, 52 pos$\to$neg).

### 1. Linguistic Cue Impact on Error Rate (With vs. Without Cue)

| Linguistic Cue | Reviews | XLM-R Error Rate (With / Without) | TF-IDF + LR Error Rate (With / Without) | Analytical Insight |
|:---|---:|---:|---:|:---|
| **3-Star (Mapped Neutral) Label** | 596 | **46.3% / 18.9%** | **58.1% / 24.2%** | Primary driver of error — 3★ reviews frequently blend praise & complaints. |
| **Code-Mixed Hinglish** | 450 | **40.9% / 20.6%** | **44.7% / 27.1%** | Domain shift (Twitter), romanization variance, and off-topic neutrality. |
| **Contrast Conjunctions** (*but/aber/pero/lekin*) | 1,303 | **29.7% / 19.7%** | **39.1% / 24.5%** | Bag-of-words degrades +14.7 pts vs. +10.0 pts for contextual XLM-R. |
| **Negation Markers** | 2,291 | **24.7% / 20.5%** | **32.0% / 25.4%** | Contextual self-attention handles negation scope better than n-grams. |
| **Long Reviews (> 600 chars)** | 209 | 21.5% / 22.8% | 29.2% / 29.0% | Chunked sliding-window inference prevents truncation degradation. |

- **Model Disagreements**: TF-IDF + LR and XLM-R disagree on **1,019 test reviews (24.1%)** — XLM-R is correct on **569**, LR on **307**, and neither on **143** (655 errors shared by both).

### 2. Representative Real Test-Set Misclassifications (Fine-Tuned XLM-R)

| Lang | Review Excerpt | Gold Label | XLM-R Prediction | Diagnosed Root Cause |
|:---:|:---|:---|:---|:---|
| `ja` | お勧めできない … これはひどいですね … (*"Cannot recommend … terrible"*) | Neutral (3★) | Negative (0.99) | Rating-mapping label noise; text is unequivocally negative. |
| `es` | *Buena calidad pero muy caros* (*"Good quality but very expensive"*) | Negative (2★) | Neutral (0.90) | Mixed polarity pivot around contrast word *pero*. |
| `en` | *Nice looking but stiff. Great looking but the fabric is stiff…* | Positive (4★) | Neutral (0.91) | Rating more generous than critical review phrasing. |
| `it` | *Buone margarita abbinate al cibo messicano più bianco…* | Negative | Positive (0.79) | Subtle sarcasm in translated restaurant review. |
| `hi` | स्थानीय या बस सेवा की तुलना में रेट्स अधिक हैं (*"Rates higher than local bus"*) | Negative | Positive (0.96) | Implicit comparative complaint without explicit negative words. |
| `hi-en` | *i love feeding my cat straight cans of tuna. bich loves ~ me for it* | Negative | Positive (0.96) | Slang / irony and noisy Twitter annotation. |

### 3. Documented Research Limitations
1. **Star-Rating Proxies**: 3-star reviews often combine positive and negative clauses, making neutral classification inherently ambiguous.
2. **Domain–Language Coupling**: Per-language scores reflect both linguistic complexity and source domain differences (Amazon products vs. Yelp restaurants vs. Hinglish tweets).
3. **Translated Sources & Class Coverage**: Italian Yelp and IndicSentiment Hindi originate from translated English corpora; Hindi (`n=1,152`) contains no neutral class.
4. **Compute-Bounded Scale**: Sampling capped at 3,000 reviews/language and frozen XLM-R embeddings accommodate 4 GB GPU hardware; single split/seed runs do not report bootstrap confidence intervals.
5. **Calibration Caveat**: Confidence equals maximum softmax probability (`max(P)`), not guaranteed correctness — high-confidence misclassifications are explicitly surfaced in the Error Analysis workspace.

---

## Interactive Streamlit Analytics Platform

The repository ships a cohesive, 7-page **Streamlit** application (`app.py` + `pages/`) deployed live at [linguainsight.streamlit.app](https://linguainsight.streamlit.app) with real-time single-review and bulk-CSV sentiment inference powered by the committed classical TF-IDF models (and optional fine-tuned / pretrained XLM-RoBERTa locally):

<table width="100%">
  <thead>
    <tr>
      <th colspan="2" align="center"><b>Overview Dashboard (<code>app.py</code>)</b></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="2" align="center">
        <a href="https://linguainsight.streamlit.app" target="_blank">
          <img src="assets/screenshots/01_dashboard.png" alt="LinguaInsight Overview Dashboard" width="96%">
        </a>
        <br><sub><em>Corpus KPIs (28,152 reviews, 10 languages), sentiment mix donut, global coverage bars, and workspace routing.</em></sub>
      </td>
    </tr>
    <tr>
      <th width="50%" align="center"><b>1. Single Review Analysis</b></th>
      <th width="50%" align="center"><b>2. Bulk Review Analysis</b></th>
    </tr>
    <tr>
      <td align="center">
        <a href="https://linguainsight.streamlit.app/Single_Review_Analysis" target="_blank">
          <img src="assets/screenshots/02_single_review.png" alt="Single Review Analysis Live Prediction" width="98%">
        </a>
        <br><sub><em>Live Hinglish code-mix detection (73% confidence), sentiment probability card (7 ms), and feature attributions.</em></sub>
      </td>
      <td align="center">
        <a href="https://linguainsight.streamlit.app/Bulk_Review_Analysis" target="_blank">
          <img src="assets/screenshots/03_bulk_review.png" alt="Bulk Review Analysis Batch Results" width="98%">
        </a>
        <br><sub><em>One-click 10-language sample or custom CSV batch scoring with ground-truth agreement (95% acc) and export.</em></sub>
      </td>
    </tr>
    <tr>
      <th width="50%" align="center"><b>3. Multilingual Analytics</b></th>
      <th width="50%" align="center"><b>4. Model Evaluation</b></th>
    </tr>
    <tr>
      <td align="center">
        <a href="https://linguainsight.streamlit.app/Multilingual_Analytics" target="_blank">
          <img src="assets/screenshots/04_multilingual_analytics.png" alt="Multilingual Sentiment Dashboard" width="98%">
        </a>
        <br><sub><em>Interactive 10-language filtering, corpus KPIs, sentiment composition, and length distribution telemetry.</em></sub>
      </td>
      <td align="center">
        <a href="https://linguainsight.streamlit.app/Model_Evaluation" target="_blank">
          <img src="assets/screenshots/05_model_evaluation.png" alt="Model Evaluation Benchmark" width="98%">
        </a>
        <br><sub><em>Held-out 4,223-review leaderboard highlighting XLM-R (0.728 Macro-F1) vs. fast classical baselines (1.30 ms).</em></sub>
      </td>
    </tr>
    <tr>
      <th width="50%" align="center"><b>5. Error Analysis</b></th>
      <th width="50%" align="center"><b>6. Model Comparison</b></th>
    </tr>
    <tr>
      <td align="center">
        <a href="https://linguainsight.streamlit.app/Error_Analysis" target="_blank">
          <img src="assets/screenshots/06_error_analysis.png" alt="Error Analysis Failure Modes" width="98%">
        </a>
        <br><sub><em>Failure-mode diagnostics (962 errors, 22.8%), confusion breakdown, linguistic cue uplift, and model disagreements.</em></sub>
      </td>
      <td align="center">
        <a href="https://linguainsight.streamlit.app/Model_Comparison" target="_blank">
          <img src="assets/screenshots/07_model_comparison.png" alt="Head-to-Head Model Comparison" width="98%">
        </a>
        <br><sub><em>Head-to-head TF-IDF vs. XLM-RoBERTa quality, per-language Macro-F1 deltas, and computational cost trade-offs.</em></sub>
      </td>
    </tr>
  </tbody>
</table>

| Workspace Page | Capabilities & Engineering Highlights |
|:---|:---|
| **Home Dashboard** (`app.py`) | Corpus KPIs, interactive Plotly sentiment donut & language volume charts, live model availability table, and quick workspace routing. |
| **1. Single Review Analysis** | Automatic/manual language detection with token-level Hinglish tags, multi-model inference, confidence meters, exact TF-IDF feature attributions, and XLM-R leave-one-out occlusion highlights. |
| **2. Bulk Review Analysis** | Resilient CSV ingestion (auto delimiter & encoding detection: UTF-8/UTF-16/Latin-1, malformed row reporting), batch inference up to 20,000 rows, per-language summary stats, optional ground-truth scoring, and CSV export. |
| **3. Multilingual Analytics** | Interactive exploratory breakdowns across all 10 language groups, data sources, review lengths, and frequent domain terms for either the project corpus or the latest uploaded batch. |
| **4. Model Evaluation** | Complete held-out test metrics, per-class classification reports, interactive confusion matrices, per-language F1 plots, XLM-R training curves, and language-ID accuracy tables. |
| **5. Error Analysis** | Filterable misclassified review explorer ranked by confidence, classical-vs-transformer disagreement inspector, linguistic cue uplift analytics, and documented error taxonomy. |
| **6. Model Comparison** | Side-by-side TF-IDF vs. XLM-RoBERTa accuracy, latency, training cost, per-language deltas, and architectural trade-off matrix. |

---

## Repository Directory Architecture

```
LinguaInsight/
├── .gitignore                              # Excludes raw corpora, HF cache, & large transformer weights
├── .streamlit/
│   ├── config.toml                         # Theme, upload limit (50 MB), & headless server config
│   └── secrets.toml.example                # Optional secrets template (no API keys required)
├── LICENSE                                 # MIT License
├── README.md                               # Executive engineering documentation (this document)
├── requirements.txt                        # Core & Streamlit Cloud runtime dependencies
├── requirements-transformer.txt            # Optional PyTorch / Hugging Face XLM-R training dependencies
├── app.py                                  # Streamlit Overview Dashboard entrypoint
├── run_pipeline.py                         # One-command full pipeline orchestrator
├── config/
│   └── settings.py                         # Single source of truth for paths, labels, languages & hyperparams
├── src/
│   ├── data_loader.py                      # Corpus download, parsing, cleaning, dedup, stratified split
│   ├── data_exploration.py                 # EDA telemetry and static figure generation
│   ├── preprocessing.py                    # Dual classical/transformer normalization & Indic regex tokenizer
│   ├── language_detection.py               # Hybrid langdetect + Unicode script + Hinglish lexicon detector
│   ├── classical_model.py                  # Word+Char TF-IDF + LR / Calibrated SVM / Per-Lang LR + XAI
│   ├── transformer_model.py                # XLM-RoBERTa PyTorch training, chunked inference, occlusion XAI
│   ├── prediction.py                       # Unified inference API with documented pretrained fallback
│   ├── bulk_analysis.py                    # Fault-tolerant CSV decoding and batched review analysis
│   ├── evaluation.py                       # Held-out test evaluation, per-language metrics & report export
│   ├── error_analysis.py                   # Error taxonomy, linguistic cues & model disagreement analysis
│   ├── visualization.py                    # Reusable Plotly & Matplotlib chart builders
│   └── ui.py                               # Shared Streamlit layout, CSS design system & cached loaders
├── pages/
│   ├── 1_Single_Review_Analysis.py         # Interactive single-review inference & explainability
│   ├── 2_Bulk_Review_Analysis.py           # Batch CSV ingestion, scoring & export
│   ├── 3_Multilingual_Analytics.py         # Corpus & batch multilingual EDA
│   ├── 4_Model_Evaluation.py               # Metrics, confusion matrices & training history
│   ├── 5_Error_Analysis.py                 # Error breakdown, cue statistics & disagreement audit
│   └── 6_Model_Comparison.py               # Classical vs. Transformer trade-off dashboard
├── assets/
│   └── screenshots/                        # 7 live Streamlit workspace page captures (PNG)
├── data/
│   └── processed/
│       ├── dataset_summary.json            # Measured corpus cleaning, sampling & lexicon statistics
│       └── hinglish_lexicon.csv            # 1,565-term SentiMix-derived Hinglish/English lexicon
├── models/
│   └── classical/
│       ├── tfidf_logreg.joblib             # Pre-trained shared multilingual TF-IDF + LR pipeline
│       ├── tfidf_logreg_per_language.joblib# Pre-trained 10-language specialized LR pipelines
│       ├── tfidf_svm.joblib                # Pre-trained calibrated Linear SVM pipeline
│       └── training_summary.json           # Validation C-grid results & vocabulary sizes
├── reports/
│   ├── eda_summary.json                    # Per-language length & sentiment share telemetry
│   ├── figures/                            # 4 high-resolution EDA figures (PNG)
│   └── evaluation_results/                 # Metrics JSON/CSV, classification reports & 7 benchmark PNGs
└── tests/                                  # 8 pytest modules (63 automated regression & smoke checks)
```

<sub>Note: Raw downloaded corpora (`data/raw/`), third-party processed CSV splits (`data/processed/*.csv`, `assets/sample_reviews.csv`), Hugging Face caches (`models/hf_cache/`), and fine-tuned XLM-R weights (`models/transformer/`) are excluded via `.gitignore` to respect dataset licenses and repository size limits, and are regenerated locally via `run_pipeline.py`.</sub>

---

## Hardware Environment & Automated Test Suite

### Benchmark Platform
- **Compute Environment**: 12-core Laptop CPU, NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)
- **Primary Runtime**: Python 3.11 inside project-local `.venv` (`torch 2.15`, `transformers 5.22`, `scikit-learn 1.9`, `streamlit 1.66`, `pandas 3.1`)
- **Zero Paid APIs**: All models, tokenizers, NLTK lists, and datasets are cached locally inside the project directory (`HF_HOME` and `NLTK_DATA` configured in `config/settings.py`).

### Regression & Smoke Testing (`63 passed`)

| Test Module | Verified Invariants & Edge Cases |
|:---|:---|
| `test_preprocessing.py` | Indic Devanagari vowel-sign preservation, CJK character splitting, URL/mention/number normalization, negation retention, full-width NFKC folding, transformer case/emoji preservation. |
| `test_language_detection.py` | Multi-script detection (`en/fr/de/es/it/hi/ja`), romanized & mixed-script Hinglish triggers, Italian false-positive guard, short-text warnings, empty/unsupported input handling. |
| `test_classical_model.py` | Probability simplex validity, **mathematical exactness of TF-IDF attributions** ($\sum \phi_i + b = s_c$), 2-class $\to$ 3-class alignment, serialized `.joblib` loading. |
| `test_prediction.py` | Empty-input rejection, documented fallback to pretrained XLM-R, manual language override, probability normalization and confidence invariants. |
| `test_bulk_analysis.py` | Semicolon / Latin-1 / UTF-16 CSV parsing, malformed-row skipping & reporting, column auto-detection, label normalization, preservation of extra columns. |
| `test_evaluation.py` | Hand-verified metric calculations, present-class per-language macro-F1, **strict zero train/val/test overlap** across review IDs and normalized texts. |
| `test_data_loader.py` | SentiMix CoNLL parsing, tweet detokenization, conflicting-label duplicate purging, stratified split balance. |
| `test_app_smoke.py` | Headless rendering verification across all 7 Streamlit pages plus end-to-end single-review and bulk CSV analysis flows. |

---

## Quickstart & Reproducibility Guide

### 1. Environment Setup (`.venv`)

```bash
# Clone the repository
git clone https://github.com/vsbeginner/LinguaInsight.git
cd LinguaInsight

# Create and activate a project-local virtual environment
python -m venv .venv

# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# Install core dashboard & classical ML dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# (Optional) Install PyTorch & Hugging Face dependencies for local XLM-R fine-tuning
python -m pip install -r requirements-transformer.txt
```

<sub>*GPU Acceleration (Optional)*: For CUDA-enabled NVIDIA GPUs on Windows, install the matching PyTorch CUDA wheel from [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/) inside the active `.venv`. CPU inference works out of the box.</sub>

### 2. Reproducing the Full Pipeline & Launching the Dashboard

```bash
# Run the complete end-to-end pipeline (data -> EDA -> classical -> XLM-R -> evaluation -> error analysis)
python run_pipeline.py

# Or execute individual stages:
python -m src.data_loader                         # Download & build stratified 28,152-review splits
python -m src.data_exploration                    # Compute EDA telemetry & reports/figures/*.png
python -m src.classical_model                     # Train & validate TF-IDF + LR / SVM / Per-Lang LR
python -m src.transformer_model --download-only   # Cache XLM-RoBERTa models into models/hf_cache/
python -m src.transformer_model                   # Fine-tune XLM-RoBERTa (GPU recommended)
python -m src.evaluation                          # Evaluate all 5 models on the 4,223-review test set
python -m src.error_analysis                      # Generate error summaries, cues & disagreement logs

# CPU-only quick fine-tuning option:
python -m src.transformer_model --cpu --max-train-samples 3000 --epochs 2

# Execute the automated pytest regression suite:
python -m pytest -q

# Launch the interactive Streamlit Analytics Platform (http://localhost:8501):
streamlit run app.py
```

---

## References

- Conneau, A. et al. (2020). *Unsupervised Cross-lingual Representation Learning at Scale (XLM-RoBERTa)*. ACL.
- Keung, P. et al. (2020). *The Multilingual Amazon Reviews Corpus (MARC)*. EMNLP.
- Real, L., Oshiro, M., & Mafra, A. (2019). *B2W-Reviews01: An Open Product Reviews Corpus*. STIL.
- Doddapaneni, S. et al. (2023). *Towards Leaving No Indic Language Behind (IndicXTREME / IndicSentiment)*. ACL.
- Patwa, P. et al. (2020). *SemEval-2020 Task 9: Overview of Sentiment Analysis of Code-Mixed Tweets (SentiMix)*. SemEval.
- Barbieri, F., Espinosa-Anke, L., & Camacho-Collados, J. (2022). *XLM-T: Multilingual Language Models in Twitter for Sentiment Analysis and Beyond*. LREC.
- Shuyo, N. (2010). *Language Detection Library for Java (`langdetect`)*.

---

## Candidate Profile & Institutional Details

- **Candidate Name**: Vinayak Sharma
- **Enrollment / Roll No**: 2501940012
- **GitHub Profile**: [@vsbeginner](https://github.com/vsbeginner)
- **LinkedIn Profile**: [Vinayak Sharma](https://www.linkedin.com/in/vinayak-sharma-24a8aa384/)
- **Degree Program**: Master of Computer Applications (MCA)
- **Institution**: Department of Computer Science & Engineering, K.R. Mangalam University
- **Academic Course**: Language Technologies and Text Intelligence (ETMMTI303)

---

- **Candidate Name**: Shubham Goel
- **Enrollment / Roll No**: 2501940014
- **GitHub Profile**: [@shubh29-creator](https://github.com/shubh29-creator)
- **LinkedIn Profile**: [Shubham Goel](https://www.linkedin.com/in/shubham-goel-7009112ab/)
- **Degree Program**: Master of Computer Applications (MCA)
- **Institution**: Department of Computer Science & Engineering, K.R. Mangalam University
- **Academic Course**: Language Technologies and Text Intelligence (ETMMTI303)

---

- **Candidate Name**: Tushar Singh 
- **Enrollment / Roll No**: 2501940055
- **GitHub Profile**: [@singhtushar738-prog](https://github.com/singhtushar738-prog)
- **LinkedIn Profile**: [Tushar Singh](https://www.linkedin.com/in/tushar-singh-aiml/)
- **Degree Program**: Master of Computer Applications (MCA)
- **Institution**: Department of Computer Science & Engineering, K.R. Mangalam University
- **Academic Course**: Language Technologies and Text Intelligence (ETMMTI303)

---

- **Candidate Name**: Karan Singh 
- **Enrollment / Roll No**: 2501940063
- **GitHub Profile**: [@KaranSingh-36](https://github.com/KaranSingh-36)
- **LinkedIn Profile**: [Karan Singh]
- **Degree Program**: Master of Computer Applications (MCA)
- **Institution**: Department of Computer Science & Engineering, K.R. Mangalam University
- **Academic Course**: Language Technologies and Text Intelligence (ETMMTI303)
---

<div align="center">
  <sub>Developed for academic excellence and technical portfolio showcase. Licensed under the <a href="LICENSE">MIT License</a>.</sub>
</div>
