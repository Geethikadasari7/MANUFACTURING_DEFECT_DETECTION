"""Page 2: Direct Manufacturing Report Text Analysis."""

from __future__ import annotations

import streamlit as st

from app.components.prediction_card import render_prediction_summary
from app.components.predictor_loader import load_predictor_safely
from src.inference.predictor import ManufactureSensePredictor
from src.reporting.history import append_history_entry
from src.reporting.report_builder import result_to_json_bytes, result_to_markdown

PRESET_EXAMPLES = {
    "Custom Input": "",
    "Quality Report — Surface Scratches": "The steel sheet contains several visible scratches along its surface. The finishing quality is below the acceptable production standard.",
    "Material Spec — Moisture & Contamination": "The raw material received from the supplier contains excessive moisture and foreign particles, making it unsuitable for the intended production process.",
    "Process Log — Temperature Deviation": "The heating temperature reached 280°C, exceeding the specified operating limit of 220°C.",
    "Multi-Defect — Surface + Dimensional": "The steel plate contains multiple scratches, and its thickness exceeds the specified tolerance by 0.35 mm.",
    "Normal — Passed Inspection": "The manufactured components passed dimensional inspection and complied with the required material specifications.",
    "Negation — No Cracks Found": "The forged turbine blade was inspected for cracks and none were found.",
    "Historical — Previous Batch vs Current": "The previous batch had cracks, but the current batch passed inspection.",
    "Unknown — Insufficient Info": "Batch B-409 placed on temporary hold pending metallurgical lab results; insufficient information to confirm material compliance.",
}


def render_analyze_text(get_predictor_fn) -> None:
    st.header("Analyze Manufacturing Text")
    st.caption("Paste an inspection observation, maintenance log, raw material specification, or NCR statement.")

    col_preset, col_model = st.columns([1.4, 1.0])
    preset = col_preset.selectbox("Load Sample Report", list(PRESET_EXAMPLES.keys()))
    model_choice = col_model.selectbox(
        "Inference Model",
        [
            ("manufacturesense_dl", "MANUFACTURING_DEFECT_DETECTION (Proposed DistilBERT)"),
            ("linear_svm", "TF-IDF + Linear SVM (Baseline)"),
            ("logistic_regression", "TF-IDF + Logistic Regression (Baseline)"),
            ("bilstm", "BiLSTM (Deep Learning Baseline)"),
        ],
        format_func=lambda x: x[1],
    )

    default_text = PRESET_EXAMPLES[preset]
    report_text = st.text_area(
        "Manufacturing Report Text",
        value=default_text,
        height=140,
        placeholder="Enter inspection findings, machine logs, material test results, or process parameters...",
    )

    m1, m2, m3 = st.columns(3)
    product_name = m1.text_input("Product / Material", placeholder="e.g., Rolled steel sheet")
    stage = m2.text_input("Manufacturing Stage", placeholder="e.g., Final QC Inspection")
    machine = m3.text_input("Machine / Equipment", placeholder="e.g., CNC Mill-02")

    if st.button("Analyze Report", type="primary", width="content"):
        cleaned_input = report_text.strip()
        if not cleaned_input:
            st.warning("Please enter manufacturing text to analyze.")
            return

        predictor = load_predictor_safely(get_predictor_fn, model_choice[0])
        if predictor is None:
            return

        try:
            result = predictor.analyze_document(cleaned_input)
        except Exception as exc:
            st.error(f"Analysis failed unexpectedly: {exc}", title="Inference error", icon=":material/error:")
            return

        try:
            append_history_entry(
                result=result,
                source_kind="Direct Text",
                source_ref=cleaned_input[:120],
                product_name=product_name,
                manufacturing_stage=stage,
                machine=machine,
            )
        except Exception as exc:
            st.warning(f"Prediction completed, but saving to inspection history failed: {exc}")

        st.divider()
        render_prediction_summary(result, report_text, predictor.thresholds)

        d1, d2 = st.columns(2)
        d1.download_button(
            "Download Markdown Report",
            data=result_to_markdown(result, source_name=product_name or "Direct Text Input"),
            file_name="manufacturesense_report.md",
            mime="text/markdown",
        )
        d2.download_button(
            "Download JSON Report",
            data=result_to_json_bytes(result, source_name=product_name or "Direct Text Input"),
            file_name="manufacturesense_report.json",
            mime="application/json",
        )
