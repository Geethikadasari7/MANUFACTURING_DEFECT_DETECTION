"""Page 3: Document Upload and Section-Wise Inspection Analysis."""

from __future__ import annotations

import streamlit as st

from app.components.prediction_card import render_prediction_summary
from src.document_processing.extractor import extract_document_text
from src.inference.predictor import ManufactureSensePredictor
from src.reporting.history import append_history_entry
from src.reporting.report_builder import result_to_csv_bytes, result_to_json_bytes, result_to_markdown


def render_upload_document(get_predictor_fn) -> None:
    st.header("Upload Manufacturing Documents")
    st.caption("Supports PDF (.pdf), Word (.docx), Plain Text (.txt), and CSV (.csv). Long documents are automatically sectioned and deduplicated.")

    c1, c2 = st.columns([1.4, 1.0])
    uploaded = c1.file_uploader("Choose a manufacturing document", type=["pdf", "docx", "txt", "csv"])
    model_choice = c2.selectbox(
        "Model",
        [
            ("manufacturesense_dl", "MANUFACTURING_DEFECT_DETECTION (Proposed DistilBERT)"),
            ("linear_svm", "TF-IDF + Linear SVM"),
            ("logistic_regression", "TF-IDF + Logistic Regression"),
            ("bilstm", "BiLSTM Baseline"),
        ],
        format_func=lambda x: x[1],
        key="doc_model_select",
    )
    enable_ocr = st.checkbox("Enable Tesseract OCR fallback for scanned PDFs (if installed)", value=True)

    if uploaded is None:
        return

    if st.button("Extract & Analyze Document", type="primary"):
        try:
            doc = extract_document_text(
                uploaded.getvalue(),
                filename=uploaded.name,
                enable_ocr=enable_ocr,
            )
        except Exception as exc:
            st.error(f"Document extraction failed: {exc}")
            return

        for warn in doc.warnings:
            st.warning(warn)

        st.success(f"Extracted **{len(doc.sections)}** section(s) from `{doc.filename}` ({doc.file_type}).")

        predictor: ManufactureSensePredictor = get_predictor_fn(model_choice[0])
        result = predictor.analyze_document(doc.sections)

        append_history_entry(
            result=result,
            source_kind=f"Document ({doc.file_type})",
            source_ref=doc.filename,
        )

        st.divider()
        render_prediction_summary(result, doc.raw_text[:2500], predictor.thresholds)

        st.subheader("Section-by-Section Analysis")
        for sec in result.section_results:
            cats = ", ".join(sec.predicted_categories) if sec.predicted_categories else "Normal / None"
            with st.expander(f"Section {sec.section_index + 1} — {sec.defect_present} | {cats} | Severity: {sec.severity}"):
                st.write(sec.text)
                st.caption(f"Finding: {sec.finding_type} | Explanation: {sec.explanation}")

        st.subheader("Export Document Analysis")
        b1, b2, b3 = st.columns(3)
        b1.download_button(
            "Download CSV Breakdown",
            data=result_to_csv_bytes(result, source_name=doc.filename),
            file_name=f"{doc.filename}_analysis.csv",
            mime="text/csv",
        )
        b2.download_button(
            "Download Markdown Report",
            data=result_to_markdown(result, source_name=doc.filename),
            file_name=f"{doc.filename}_analysis.md",
            mime="text/markdown",
        )
        b3.download_button(
            "Download JSON Report",
            data=result_to_json_bytes(result, source_name=doc.filename),
            file_name=f"{doc.filename}_analysis.json",
            mime="application/json",
        )
