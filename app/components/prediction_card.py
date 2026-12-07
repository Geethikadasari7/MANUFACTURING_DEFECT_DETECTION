"""Prediction summary card UI component."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict

import streamlit as st

from app.components.charts import plot_probability_bars
from app.components.report_viewer import render_highlighted_text

if TYPE_CHECKING:
    from src.inference.predictor import DocumentAnalysisResult


def render_prediction_summary(result: DocumentAnalysisResult, original_text: str, thresholds: Dict[str, float]) -> None:
    """Render structured defect detection, severity, evidence, and explanation."""
    col1, col2, col3, col4 = st.columns(4)

    status_badge = {
        "Yes": "🔴 Defect Detected",
        "No": "🟢 Normal / No Active Defect",
        "Uncertain": "🟡 Uncertain / Insufficient Info",
    }.get(result.defect_present, result.defect_present)

    sev_badge = {
        "High": "🔴 High",
        "Medium": "🟠 Medium",
        "Low": "🟡 Low",
        "Unknown": "⚪ Unknown",
    }.get(result.severity, result.severity)

    col1.metric("Defect Status", status_badge)
    col2.metric("Severity", sev_badge)
    col3.metric("Categories Found", str(len(result.predicted_categories)))
    col4.metric("Inference Latency", f"{result.total_inference_ms:.1f} ms")

    st.markdown(f"**Finding Classification:** `{result.finding_type}` &nbsp;|&nbsp; **Model:** `{result.model_name}`")
    if result.predicted_categories:
        st.markdown("**Predicted Defect Categories:** " + ", ".join(f"`{c}`" for c in result.predicted_categories))
    else:
        st.markdown("**Predicted Defect Categories:** `Normal / None`")

    st.info(f"**Explanation:** {result.explanation}")

    left, right = st.columns([1.15, 1.0])
    with left:
        st.markdown("#### Highlighted Report & Extracted Evidence")
        render_highlighted_text(original_text, result.evidence)
        if result.evidence:
            for ev in result.evidence:
                sec_lbl = f"[{ev['section']}] " if ev.get("section") else ""
                st.markdown(f"- {sec_lbl}**{ev['category']}** ({ev.get('match_type', 'Explicit')}): `\"{ev['span']}\"`")
        else:
            st.caption("No defect evidence spans extracted.")

    with right:
        st.plotly_chart(plot_probability_bars(result.category_probabilities, thresholds), width="stretch")
