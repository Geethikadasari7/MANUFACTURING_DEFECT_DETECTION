# Development & Maintenance Guidelines

This repository (**MANUFACTURING_DEFECT_DETECTION**) is independently developed and maintained by a single developer under the problem statement **Deep Learning-Based Defect Detection in Manufacturing**. All updates and improvements follow the guidelines below to preserve code quality, reproducibility, and experimental integrity.

## Scope of Responsibilities

All project components are developed and maintained individually, including:

- Dataset sourcing, cleaning, preprocessing, and deduplication.
- TF-IDF + Logistic Regression, Linear SVM, and BiLSTM baseline models.
- Proposed DistilBERT model (`MANUFACTURING_DEFECT_DETECTION`), multi-seed experiments, ablations, and external evaluation.
- PDF/DOCX/TXT/CSV extraction, evidence highlighting, prediction history, and Streamlit UI.
- Testing, documentation, and overall project integration.

## Branch & Verification Guidelines

1. Always keep `main` in a verified, reproducible state before creating an experiment or feature branch (e.g., `feature/clause-inference` or `fix/pdf-upload`).
2. Self-review all diffs and verify documentation consistency before merging changes into `main`.
3. Never tune parameters or thresholds using `test.csv` or `data/external/external_manufacturing_eval.csv`.
4. Do not commit `.venv/`, `__pycache__/`, or model weights (`*.pt`, `*.joblib`).
5. Run `pytest -v` before merging changes.
6. If you modify the UI or inference pipeline, also run:

   ```bash
   python scripts/validate_app_e2e.py