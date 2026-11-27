"""Page 1: Industrial Quality Inspection Dashboard."""

from __future__ import annotations

import streamlit as st

from app.components.charts import plot_category_distribution
from src.reporting.history import get_dashboard_summary


def render_dashboard() -> None:
    st.header("Quality Inspection Overview")
    st.caption("Live analytics across analyzed manufacturing reports, maintenance logs, and quality documents.")

    summary = get_dashboard_summary()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Reports Analyzed", summary["total_reports"])
    c2.metric("Defect Reports", summary["defect_reports"])
    c3.metric("Normal Reports", summary["normal_reports"])
    c4.metric("Most Frequent Defect", summary["most_frequent_defect"])

    st.divider()
    col_l, col_r = st.columns([1.2, 1.0])
    with col_l:
        if summary["total_reports"] > 0:
            st.plotly_chart(
                plot_category_distribution(summary["category_counts"], title="Detected Defect Category Distribution"),
                width="stretch",
            )
        else:
            st.info("No reports analyzed yet. Use **Analyze Text** or **Upload Documents** to populate live inspection telemetry.")
    with col_r:
        st.subheader("Recent Inspection Activity")
        recent_df = summary["recent_df"]
        if len(recent_df) > 0:
            cols = ["timestamp_utc", "source_kind", "defect_present", "predicted_categories", "severity"]
            st.dataframe(recent_df[cols].head(10), width="stretch", hide_index=True)
        else:
            st.caption("Recent analyses will appear here once reports are evaluated.")
