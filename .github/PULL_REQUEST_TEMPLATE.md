## Summary

<!-- Briefly describe what this pull request changes and why. -->

## Affected Component

- [ ] Data Engineering (`src/data/`, `src/preprocessing/`, `data/`)
- [ ] NLP Modeling & Training (`src/models/`, `src/training/`, `scripts/`)
- [ ] Evaluation & QA (`src/evaluation/`, `src/inference/`, `tests/`, `reports/`)
- [ ] Streamlit Frontend & Document Processing (`app/`, `src/document_processing/`, `src/reporting/`)
- [ ] Documentation (`README.md`, `docs/`)

## Reproducibility & Integrity Checklist

- [ ] No test data (`test.csv` or `external_manufacturing_eval.csv`) was used for training, tuning, or threshold selection.
- [ ] No machine-specific absolute paths were introduced.
- [ ] No binary checkpoints (`*.pt`, `*.joblib`) or temporary caches are staged.
- [ ] `pytest -v` passes locally after the final edit.
- [ ] If inference or UI changed, `python scripts/validate_app_e2e.py` passed.
