# `app/` — Streamlit Quality Inspection Frontend

Multi-page Streamlit interface consuming trained checkpoints via `ManufactureSensePredictor` (`src/inference/predictor.py`) and saved experiment JSONs from `experiments/results/`.

## Structure

- `main.py` — `st.navigation` router and `@st.cache_resource` predictor loader.
- `app_pages/dashboard.py` — Live inspection KPIs and defect distribution.
- `app_pages/analyze_text.py` — Direct text inspection with preset examples, metadata inputs, evidence highlighting, and report downloads.
- `app_pages/upload_document.py` — PDF, DOCX, TXT, and CSV upload with section-by-section analysis and deduplicated exports.
- `app_pages/model_comparison.py` — Interactive Plotly comparisons backed directly by `comparison_summary.json` and `ablation_results.json`.
- `app_pages/inspection_history.py` — Filterable audit log with CSV export.
- `app_pages/model_information.py` — Model architecture, training configuration, dataset summary, and limitations.
- `components/` — Shared Plotly charts, prediction summary cards, and HTML-escaped evidence highlighting.

## Local Verification

```bash
python scripts/validate_app_e2e.py
python run.py
```
