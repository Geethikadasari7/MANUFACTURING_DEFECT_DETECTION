"""Main entry point for MANUFACTURING_DEFECT_DETECTION Streamlit application.

Independently developed and maintained for Deep Learning-Based Defect Detection in Manufacturing.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if TYPE_CHECKING:
    from src.inference.predictor import ManufactureSensePredictor


@st.cache_resource(show_spinner="Loading trained NLP model...")
def get_predictor(model_key: str) -> ManufactureSensePredictor:
    from src.inference.predictor import ManufactureSensePredictor

    return ManufactureSensePredictor(model_key=model_key)


def _page_dashboard() -> None:
    from app.app_pages.dashboard import render_dashboard

    render_dashboard()


def _page_analyze_text() -> None:
    from app.app_pages.analyze_text import render_analyze_text

    render_analyze_text(get_predictor)


def _page_upload_document() -> None:
    from app.app_pages.upload_document import render_upload_document

    render_upload_document(get_predictor)


def _page_model_comparison() -> None:
    from app.app_pages.model_comparison import render_model_comparison

    render_model_comparison()


def _page_inspection_history() -> None:
    from app.app_pages.inspection_history import render_inspection_history

    render_inspection_history()


def _page_model_information() -> None:
    from app.app_pages.model_information import render_model_information

    render_model_information()


def main() -> None:
    st.set_page_config(
        page_title="MANUFACTURING_DEFECT_DETECTION — Defect Detection",
        page_icon=":material/precision_manufacturing:",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    page = st.navigation(
        [
            st.Page(
                _page_dashboard,
                title="Dashboard",
                icon=":material/dashboard:",
                url_path="dashboard",
                default=True,
                help="Live inspection KPIs, defect distribution charts, and recent activity.",
            ),
            st.Page(
                _page_analyze_text,
                title="Analyze Text",
                icon=":material/text_snippet:",
                url_path="analyze_text",
                help="Classify a single inspection note, maintenance log, or NCR statement.",
            ),
            st.Page(
                _page_upload_document,
                title="Upload Documents",
                icon=":material/upload_file:",
                url_path="upload_document",
                help="Extract and classify defects from PDF, DOCX, TXT, and CSV files.",
            ),
            st.Page(
                _page_model_comparison,
                title="Model Comparison",
                icon=":material/bar_chart:",
                url_path="model_comparison",
                help="Compare test-set metrics, PR curves, confusion matrices, and ablations.",
            ),
            st.Page(
                _page_inspection_history,
                title="Inspection History",
                icon=":material/history:",
                url_path="inspection_history",
                help="Filter and export the persistent inspection history CSV log.",
            ),
            st.Page(
                _page_model_information,
                title="Model Information",
                icon=":material/info:",
                url_path="model_information",
                help="View DistilBERT architecture, training configuration, and limitations.",
            ),
        ],
        position="sidebar",
    )

    with st.sidebar:
        st.title("MANUFACTURING_DEFECT_DETECTION")
        st.caption("Deep Learning-Based Defect Detection in Manufacturing")
        st.divider()
        st.caption("6-Category Multi-Label Taxonomy + Severity + Evidence Highlighting")

    page.run()


if __name__ == "__main__":
    main()
