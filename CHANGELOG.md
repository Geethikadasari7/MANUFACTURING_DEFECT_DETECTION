
# Changelog

Project milestone log documenting the development and improvements of `MANUFACTURING_DEFECT_DETECTION`.

## [1.1.0] — De-Leaking, External Evaluation & Multi-Label Improvements

- Archived initial `v1` dataset splits (`data/processed/v1_archive/`).
- Improved canonical near-duplicate grouping (`30 → 1` cross-split pairs).
- Filtered OpenFDA software/design noise and prepared the final `v2` dataset.
- Created a zero-overlap external benchmark containing `114` CPSC/NHTSA/MaintNet records.
- Conducted 3-seed DistilBERT reproducibility experiments (`42, 123, 456`).
- Implemented clause-aware multi-label inference and regularized classification thresholds.
- Improved sentence-level negation handling using `assess_context_status`.
- Added reliability tests in `tests/test_reliability.py`.
- Re-evaluated Logistic Regression, Linear SVM, and BiLSTM baselines.
- Updated model comparison metrics and external evaluation results.
- Verified Streamlit application functionality and end-to-end testing.

## [1.0.0] — Initial Models, Ablations & Dashboard

- Implemented TF-IDF + Logistic Regression and Linear SVM baselines.
- Developed and trained the PyTorch BiLSTM model.
- Fine-tuned the proposed DistilBERT model (`MANUFACTURING_DEFECT_DETECTION`) for multi-task defect and severity classification.
- Conducted `E1–E5` ablation experiments.
- Created the Google Colab training notebook.
- Developed PDF/DOCX/TXT/CSV document extraction.
- Implemented evidence highlighting and CSV prediction history logging.
- Built a 6-page Streamlit dashboard.
- Integrated model inference, document processing, and visualization components.

## [0.1.0] — Initial Setup & Dataset Ingestion

- Created the project repository structure.
- Defined manufacturing defect categories and taxonomy in `src/config.py`.
- Implemented MaintIE, MaintNet, and OpenFDA dataset ingestion scripts.
- Established dataset preprocessing and validation workflows.
- Created the initial project configuration and development environment.

---

**Project:** `MANUFACTURING_DEFECT_DETECTION`

**Problem Statement:** Deep Learning-Based Defect Detection in Manufacturing

**Development:** Independently designed and implemented by the project author.
