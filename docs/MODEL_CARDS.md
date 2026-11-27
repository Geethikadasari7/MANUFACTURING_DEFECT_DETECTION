# MANUFACTURING_DEFECT_DETECTION — Model Cards

**Problem Statement:** Deep Learning-Based Defect Detection in Manufacturing

---

## Model Card 1: TF-IDF + Logistic Regression (`Model A`)

- **Model Type**: Sparse linear baseline (`TfidfVectorizer` word 1–2 n-grams, `max_features=12,000`, `sublinear_tf=True`, `min_df=2` + `OneVsRestClassifier(LogisticRegression(C=2.0, class_weight="balanced"))`).
- **Intended Use**: Fast CPU baseline for high-throughput keyword-rich defect triage.
- **Training Data**: `data/processed/train.csv` (`1,349` v2 records / `1,406` v1 records).
- **Strengths**: Sub-millisecond CPU inference (`~0.03 ms/sample`), `0.22 MB` disk size, transparent linear weights.
- **Limitations**: Bag-of-n-grams struggles with long-range negation, contrastive phrasing, and unseen domain vocabulary (`External Macro F1 = 0.2992` on v1).

---

## Model Card 2: TF-IDF + Linear SVM (`Model B`)

- **Model Type**: Sparse linear margin baseline (`TfidfVectorizer` + `OneVsRestClassifier(CalibratedClassifierCV(LinearSVC(C=2.0, class_weight="balanced"), cv=3))`).
- **Intended Use**: Strong traditional ML comparison baseline with Platt-calibrated probabilities.
- **Strengths**: Very fast (`~0.07 ms/sample`), `0.46 MB` disk size, strong on explicit in-domain lexical patterns.
- **Limitations**: Sensitive to template overlap (`v1 -> v2` drop when near-duplicates were grouped) and unseen external terminology (`External Macro F1 = 0.2968` on v1).

---

## Model Card 3: BiLSTM (`Model C`)

- **Model Type**: 2-layer Bidirectional LSTM in PyTorch (`embed_dim=128`, `hidden_dim=128`, `dropout=0.35`, masked mean + max pooling, `BCEWithLogitsLoss` with clipped `pos_weight`, early stopping on validation Macro F1).
- **Intended Use**: Deep learning baseline trained from scratch on domain vocabulary (`max_size=12,000`, `min_freq=2`).
- **Strengths**: Captures sequential word order better than bag-of-words (`~0.9–1.0 ms/sample`, `~3.5 MB`).
- **Limitations**: Randomly initialized embeddings underperform pretrained transformers on ~1.3k training examples and out-of-vocabulary external texts.

---

## Model Card 4: MANUFACTURING_DEFECT_DETECTION (`Model D` — Proposed DistilBERT)

- **Model Type**: Fine-tuned `distilbert-base-uncased` (Apache 2.0, 66M parameters) with `[CLS]` + attention-masked mean pooling projection (`1536 -> 768`, GELU, Dropout `0.25`), 6-class multi-label defect head (`BCEWithLogitsLoss` with clipped `pos_weight`), and 3-class severity head (`Low/Medium/High`, `CrossEntropyLoss(ignore_index=-100)`).
- **Inference Pipeline**: Clause-aware inference for non-negated compound sentences + validation-tuned regularized thresholds (`[0.35, 0.65]`) + deterministic contextual status/negation/uncertainty checks + verbatim evidence span highlighting.
- **Strengths**: Best overall in-domain Micro/Macro F1 and strongest external cross-domain generalization (`+15.9 pp` Macro F1 over Linear SVM on CPSC/NHTSA).
- **Limitations**: Higher CPU latency (`~35–40 ms/sample`) and disk size (`~258 MB`), detects reported defects in text rather than physically verifying parts, and requires human QA sign-off on `Uncertain` or `High`-severity alerts.
