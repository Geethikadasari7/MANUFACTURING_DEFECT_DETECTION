"""Page 3: Document Upload and Section-Wise Inspection Analysis."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.prediction_card import render_prediction_summary
from app.components.predictor_loader import load_predictor_safely
from src.reporting.history import append_history_entry
from src.reporting.report_builder import result_to_csv_bytes, result_to_json_bytes, result_to_markdown


def _render_single_document_analysis(doc, result, thresholds: dict[str, float]) -> None:
    """Render detailed single-document prediction summary, sections, and exports."""
    for warn in doc.warnings:
        st.warning(warn)

    st.success(f"Extracted **{len(doc.sections)}** section(s) from `{doc.filename}` ({doc.file_type}).")
    st.divider()
    render_prediction_summary(result, doc.raw_text[:2500], thresholds)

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
        key=f"dl_csv_{doc.filename}",
    )
    b2.download_button(
        "Download Markdown Report",
        data=result_to_markdown(result, source_name=doc.filename),
        file_name=f"{doc.filename}_analysis.md",
        mime="text/markdown",
        key=f"dl_md_{doc.filename}",
    )
    b3.download_button(
        "Download JSON Report",
        data=result_to_json_bytes(result, source_name=doc.filename),
        file_name=f"{doc.filename}_analysis.json",
        mime="application/json",
        key=f"dl_json_{doc.filename}",
    )


def render_upload_document(get_predictor_fn) -> None:
    st.header("Upload Manufacturing Documents")
    st.caption("Supports single or batch uploads of PDF (.pdf), Word (.docx), Plain Text (.txt), and CSV (.csv) files.")

    c1, c2 = st.columns([1.4, 1.0])
    uploaded_files = c1.file_uploader(
        "Choose manufacturing document(s)",
        type=["pdf", "docx", "txt", "csv"],
        accept_multiple_files=True,
    )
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

    if not uploaded_files:
        return

    btn_label = "Extract & Analyze Document" if len(uploaded_files) == 1 else f"Extract & Analyze {len(uploaded_files)} Documents"
    if not st.button(btn_label, type="primary"):
        return

    predictor = load_predictor_safely(get_predictor_fn, model_choice[0])
    if predictor is None:
        return

    from src.document_processing.extractor import extract_document_text

    processed = []
    for uploaded in uploaded_files:
        try:
            doc = extract_document_text(
                uploaded.getvalue(),
                filename=uploaded.name,
                enable_ocr=enable_ocr,
            )
            result = predictor.analyze_document(doc.sections)
            try:
                append_history_entry(
                    result=result,
                    source_kind=f"Document ({doc.file_type})",
                    source_ref=doc.filename,
                )
            except Exception as hist_exc:
                st.warning(f"History logging failed for `{uploaded.name}`: {hist_exc}")
            processed.append((doc, result))
        except Exception as exc:
            st.error(
                f"Could not process `{uploaded.name}`: {exc}",
                title="Document processing error",
                icon=":material/error:",
            )

    if not processed:
        return

    if len(processed) == 1 and len(uploaded_files) == 1:
        doc, result = processed[0]
        _render_single_document_analysis(doc, result, predictor.thresholds)
        return

    st.success(f"Completed batch analysis for **{len(processed)}** of **{len(uploaded_files)}** document(s).")
    summary_rows = [
        {
            "Filename": doc.filename,
            "Type": doc.file_type,
            "Sections": len(doc.sections),
            "Defect Present": result.defect_present,
            "Categories": ", ".join(result.predicted_categories) if result.predicted_categories else "Normal / None",
            "Severity": result.severity,
            "Latency (ms)": round(result.total_inference_ms, 2),
        }
        for doc, result in processed
    ]
    summary_df = pd.DataFrame(summary_rows)
    st.subheader("Batch Analysis Summary")
    st.dataframe(summary_df, width="stretch", hide_index=True)
    st.download_button(
        "Download Batch Summary CSV",
        data=summary_df.to_csv(index=False).encode("utf-8"),
        file_name="manufacturesense_batch_summary.csv",
        mime="text/csv",
        key="dl_batch_csv",
    )

    st.subheader("Per-Document Details")
    for idx, (doc, result) in enumerate(processed):
        cats = ", ".join(result.predicted_categories) if result.predicted_categories else "Normal / None"
        with st.expander(f"{idx + 1}. {doc.filename} ({doc.file_type}) — {result.defect_present} | {cats} | Severity: {result.severity}"):
            for warn in doc.warnings:
                st.warning(warn)
            render_prediction_summary(result, doc.raw_text[:2500], predictor.thresholds)
