"""Page 5: Inspection History Log & CSV Export."""

from __future__ import annotations

import streamlit as st

from src.reporting.history import clear_history, load_history


@st.fragment
def _render_history_table(df) -> None:
    search_query = st.text_input(
        "Search inspection history",
        type="search",
        live=True,
        placeholder="Search by source, product, machine, category, evidence, or explanation...",
        key="history_search",
    ).strip()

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

    mask = df["defect_present"].isin(status_filter) & df["severity"].isin(sev_filter)
    if search_query:
        q = search_query.lower()
        search_cols = [
            "source_ref",
            "product_name",
            "manufacturing_stage",
            "machine",
            "predicted_categories",
            "evidence_summary",
            "explanation",
        ]
        text_match = df[search_cols[0]].fillna("").astype(str).str.lower().str.contains(q, regex=False)
        for col in search_cols[1:]:
            text_match = text_match | df[col].fillna("").astype(str).str.lower().str.contains(q, regex=False)
        mask = mask & text_match

    filtered = df[mask].iloc[::-1]
    st.caption(f"Showing **{len(filtered)}** of **{len(df)}** inspection record(s).")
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


def render_inspection_history() -> None:
    st.header("Inspection History")
    st.caption("Persistent audit log of all text and document defect inspections.")

    df = load_history()
    if len(df) == 0:
        st.info("Inspection history is currently empty. Analyze a report or upload a document first.")
        return

    _render_history_table(df)
