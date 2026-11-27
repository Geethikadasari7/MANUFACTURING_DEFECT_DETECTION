
# MANUFACTURING_DEFECT_DETECTION — Technical & Placement Defense Guide

**Problem Statement:** Deep Learning-Based Defect Detection in Manufacturing

This document prepares me to present, demonstrate, and defend my individual project, **MANUFACTURING_DEFECT_DETECTION**, during an academic capstone review or technical placement interview.

---

## 1. Problem Statement & Industry Motivation

Manufacturing facilities generate large volumes of unstructured text daily:
- Quality inspection logs & Non-Conformance Reports (NCRs)
- Incoming raw material specifications & supplier Certificates of Analysis
- Machine maintenance work orders & technician logs
- Production line deviations & SOP compliance notes

Manually triaging these text logs is slow, inconsistent, and error-prone. **Why NLP instead of keyword matching?**
- A single word like *"crack"* or *"leak"* does not always mean an active defect:
  - *"The product has a crack."* → **Active Defect**
  - *"The product was inspected for cracks and none were found."* → **Normal (Negation)**
  - *"The previous batch had cracks, but the current batch passed inspection."* → **Historical (Current Normal)**
  - *"Batch B-409 placed on hold pending metallurgical lab results."* → **Uncertain / Insufficient Info**
- Furthermore, one report often describes **multiple co-occurring defects** (e.g., surface scratches AND dimensional out-of-tolerance), requiring **multi-label classification** rather than single-class assumptions.

---

## 2. Dataset & Leakage-Resistant Engineering

- **Real-World Public Corpora (~96% of dataset)**:
  1. **MaintIE (`nlp-tlp/maintie`, MIT License)**: Expert-annotated industrial maintenance work orders (`gold_release.json` + `silver_release.json`).
  2. **Cleaned MaintNet (Akhbardeh et al., COLING 2020)**: Real mechanical maintenance problem/action logs, including genuine negative inspection confirmations (`NO LEAKS NOTED`, `NO DEFECTS NOTED`, `INDICATED NORMAL`).
  3. **OpenFDA Medical Device Recalls (Public Domain)**: Real product manufacturing quality recalls covering sterility, labeling compliance, process control, weld defects, dimensional failures, and contamination.
- **Curated Domain Calibration (~4% of dataset)**: Expert-annotated multi-label reports, negation pairs, historical/resolved/hypothetical statements, and uncertain/insufficient-info samples.
- **Leakage Prevention**:
  - Exact normalized deduplication before splitting.
  - Near-duplicate clustering (Jaccard >= 0.85) and group-aware multi-label stratified splitting (`70% Train / 15% Validation / 15% Test`).
  - Test set remains completely untouched during model selection, hyperparameter tuning, and threshold optimization.

---

## 3. Existing Baselines vs. Proposed Architecture

| Model | Role | Representation & Mechanism | Limitations |
|---|---|---|---|
| **Model A: TF-IDF + Logistic Regression** | Traditional ML Baseline | Unigram/Bigram TF-IDF + One-vs-Rest LR (`class_weight="balanced"`) | Bag-of-n-grams struggles with long-range negation, contrast (`but`), and unseen synonyms |
| **Model B: TF-IDF + Linear SVM** | Strong Linear Baseline | Unigram/Bigram TF-IDF + Calibrated One-vs-Rest LinearSVC | High sparse linear accuracy on explicit keywords, but lacks contextual semantics |
| **Model C: BiLSTM** | Deep Learning Baseline | Learned word embeddings + 2-layer BiLSTM + masked mean/max pooling | Trained from scratch on limited domain vocabulary; lacks pretrained linguistic knowledge |
| **Model D: MANUFACTURING_DEFECT_DETECTION (Proposed DistilBERT)** | Pretrained Transformer Multi-Task | Fine-tuned `distilbert-base-uncased` (`[CLS]` + masked mean pooling) + Dropout + Multi-Label Defect Head (`BCEWithLogitsLoss`) + Severity Head (`CrossEntropyLoss`, `ignore_index=-100`) | Higher memory/compute footprint than linear TF-IDF models |

> **Research Framing Honesty**: I do **not** claim to have invented a new transformer architecture from scratch. My research contribution is the **manufacturing-specific multi-task fine-tuning pipeline**, domain-safe augmentation, class imbalance handling, validation threshold optimization, contextual uncertainty handling, and verbatim evidence extraction validated quantitatively against strong baselines.

---

## 4. Key Design Choices to Defend in Interviews

1. **Why DistilBERT instead of BERT-base or GPT APIs?**
   - DistilBERT retains ~97% of BERT's language understanding with 40% fewer parameters and ~60% faster CPU inference, making it deployable locally on a standard laptop without paid external LLM APIs or data-privacy leakage.
2. **Why Multi-Task Learning (Defect + Severity) with `ignore_index=-100`?**
   - Non-defective and uncertain reports do not have meaningful defect severities (`Low/Medium/High`). Masking them with `ignore_index=-100` prevents noisy gradients from distorting the severity head while sharing contextual representations across defect and severity prediction.
3. **Why Optimize Per-Class Thresholds on Validation?**
   - Multi-label datasets are imbalanced (e.g., `Dimensional Defects` and `Material Defects` appear less often than `Surface Defects`). Selecting per-class F1-maximizing thresholds on `val.csv` improves minority-class recall without leaking `test.csv`.
4. **Why Deterministic Evidence Highlighting instead of Generative Explanations?**
   - In industrial quality assurance, hallucinated root causes or invented measurements are unacceptable. Verbatim substring extraction + deterministic templates provide grounded explanations based on the original document.
5. **Why Section Long Documents?**
   - Classifying a 10-page inspection PDF as one truncated 128/512-token input drops defects on later pages. Sectioning preserves structure, detects defects per section, and deduplicates repeated mentions.

---

## 5. Live Demo Checklist (5-Minute Placement Walkthrough)

1. Launch `python run.py` (or `streamlit run app/main.py`).
2. **Page 1 (Dashboard)**: Show live inspection KPIs and defect distribution.
3. **Page 2 (Analyze Text)**:
   - Test *Surface Scratches*, *Multi-Defect (Surface + Dimensional)*, *Negation ("none were found")*, *Historical ("previous batch... current batch passed")*, and *Unknown ("pending lab results")*.
   - Point out exact highlighted evidence spans and per-category confidence bars.
4. **Page 3 (Upload Documents)**: Upload a multi-section `.txt`/`.pdf`/`.docx`/`.csv` report and show section-by-section breakdown + downloadable CSV/Markdown/JSON reports.
5. **Page 4 (Model Comparison)**: Walk through the actual test-set comparison table, PR curves, confusion matrices, and E1–E5 ablation study.
6. **Page 5 & 6 (History & Model Info)**: Export CSV audit log and explain architecture, dataset licenses, and limitations.
