# `src/` — Core Pipeline Packages

Modular Python packages separating data engineering, modeling, evaluation, inference, and document processing:

- `config.py` — Shared taxonomy labels, dataset schema, random seeds, and relative directory paths.
- `preprocessing/` — Negation-safe normalization, document sectioning, and compound clause segmentation.
- `data/` — Dataset ingestion (`build_dataset.py`), schema verification (`schema.py`), group-stratified splitting (`split_dataset.py`), and domain augmentation (`augmentation.py`).
- `models/` — Model definitions and serialization for `baselines.py`, `bilstm.py`, and `manufacturesense_dl.py`.
- `training/` — Reproducible training loops (`train_baselines.py`, `train_bilstm.py`, `train_proposed.py`).
- `evaluation/` — Multi-label metrics, regularized threshold optimization, bootstrap CIs, and severity metrics.
- `inference/` — Unified predictor (`predictor.py`) and sentence-scoped context/evidence extraction (`evidence_extractor.py`).
- `document_processing/` — PDF (with optional Tesseract OCR), DOCX, TXT, and CSV text extraction.
- `reporting/` — Persistent CSV inspection history and Markdown/CSV/JSON report exporters.

> See [CONTRIBUTING.md](../CONTRIBUTING.md) and [docs/WORKFLOW.md](../docs/WORKFLOW.md) before modifying shared interfaces.
