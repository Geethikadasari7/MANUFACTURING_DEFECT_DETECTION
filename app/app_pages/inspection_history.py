"""Page 5: Inspection History Log & CSV Export."""

from __future__ import annotations

import streamlit as st

from src.reporting.history import clear_history, load_history


def render_inspection_history() -> None:
    st.header("Inspection History")
    st.caption("Persistent audit log of all text and document defect inspections.")

    df = load_history()
    if len(df) == 0:
        st.info("Inspection history is currently empty. Analyze a report or upload a document first.")
        return

    f1, f2 = st.columns(2)
    status_filter = f1.multiselect(
        "Filter by Defect Present",
        options=["Yes", "No", "Uncertain"],
        default=["Yes", "No", "Uncertain"],
    )
    sev_filter = f2.multiselect(
        "Filter by Severity",
        options=["High", "Medium", "Low", "Unknown"],
        default=["High", "Medium", "Low", "Unknown"],
    )

    filtered = df[df["defect_present"].isin(status_filter) & df["severity"].isin(sev_filter)].iloc[::-1]
    st.dataframe(
        filtered[
            [
                "timestamp_utc",
                "source_kind",
                "source_ref",
                "model_used",
                "defect_present",
                "predicted_categories",
                "max_confidence",
                "severity",
                "explanation",
            ]
        ],
        width="stretch",
        hide_index=True,
    )

    c1, c2 = st.columns([1, 4])
    c1.download_button(
        "Export History CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="manufacturesense_inspection_history.csv",
        mime="text/csv",
        type="primary",
    )
    if c2.button("Clear History"):
        clear_history()
        st.rerun()
