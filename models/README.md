# MANUFACTURING_DEFECT_DETECTION — Saved Model Artifacts

**Problem Statement:** Deep Learning-Based Defect Detection in Manufacturing

Trained model weights and binaries (`*.pt`, `*.joblib`, `*.safetensors`) are excluded from Git version control via `.gitignore` to keep the repository lightweight.

## Directory Layout

- `models/baselines/`
  - `logistic_regression.joblib` & `logistic_regression_metadata.json` — Model A: TF-IDF (word 1–2 n-grams) + One-vs-Rest Logistic Regression (`class_weight="balanced"`).
  - `linear_svm.joblib` & `linear_svm_metadata.json` — Model B: TF-IDF + One-vs-Rest Calibrated LinearSVC (`class_weight="balanced"`).
  - `bilstm/` — Model C: PyTorch 2-layer Bidirectional LSTM (`bilstm_weights.pt`, `bilstm_vocab.json`, `bilstm_config.json`).
- `models/proposed/manufacturesense_dl/`
  - Model D: Fine-tuned `distilbert-base-uncased` multi-task model (`model_weights.pt`, `tokenizer/`, `encoder_config/`, `model_config.json`, `label_mappings.json`, `training_config.json`, `eval_metadata.json`).

## Reproducing All Models

```bash
python scripts/train_baselines.py
python scripts/train_bilstm.py
python scripts/train_proposed_model.py
python scripts/evaluate_models.py
```
