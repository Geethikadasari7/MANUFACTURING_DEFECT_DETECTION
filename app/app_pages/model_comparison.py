"""Page 4: Experimental Model Comparison & Ablation Results."""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from app.components.charts import (
    plot_ablation_bars,
    plot_model_f1_comparison,
    plot_pr_curves_interactive,
    plot_precision_recall_bars,
)
from src.config import CATEGORY_SHORT_NAMES, DEFECT_CATEGORIES, PLOTS_DIR, RESULTS_DIR


def render_model_comparison() -> None:
    st.header("Experimental Model Comparison & Ablation Study")
    st.caption("All tables and charts below are populated directly from saved test-set evaluation artifacts.")

    comp_path = RESULTS_DIR / "comparison_summary.json"
    if not comp_path.exists():
        st.warning("Evaluation results not found yet. Run `python scripts/evaluate_models.py` first.")
        return

    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    comp_rows = comp["comparison_table"]
    st.subheader("1. Overall Model Comparison (Held-Out Test Set)")
    st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    c1.plotly_chart(plot_model_f1_comparison(comp_rows), width="stretch")
    c2.plotly_chart(plot_precision_recall_bars(comp_rows), width="stretch")

    c3, c4 = st.columns(2)
    df_eff = pd.DataFrame(comp_rows)
    c3.plotly_chart(
        px.bar(df_eff, x="Model", y="Inference Time (ms/sample)", title="Inference Latency (ms / sample)", text="Inference Time (ms/sample)"),
        width="stretch",
    )
    c4.plotly_chart(
        px.bar(df_eff, x="Model", y="Model Size (MB)", title="Saved Model Size (MB)", text="Model Size (MB)"),
        width="stretch",
    )

    st.divider()
    st.subheader("2. Per-Class Performance & Confusion Matrices")
    models_dict = comp["models"]
    selected_key = st.selectbox(
        "Inspect Model Details",
        list(models_dict.keys()),
        index=list(models_dict.keys()).index("manufacturesense_dl") if "manufacturesense_dl" in models_dict else 0,
        format_func=lambda k: models_dict[k]["display_name"],
    )
    selected = models_dict[selected_key]

    per_class_rows = []
    for cat in DEFECT_CATEGORIES:
        pc = selected["metrics"]["per_class"][cat]
        per_class_rows.append(
            {
                "Category": cat,
                "Threshold": pc["threshold"],
                "Precision": round(pc["precision"], 4),
                "Recall": round(pc["recall"], 4),
                "F1": round(pc["f1"], 4),
                "PR-AUC": round(pc["average_precision"], 4),
                "Support": pc["support"],
            }
        )
    st.dataframe(pd.DataFrame(per_class_rows), width="stretch", hide_index=True)

    left, right = st.columns([1.15, 1.0])
    with left:
        st.plotly_chart(
            plot_pr_curves_interactive(selected["pr_curves"], selected["display_name"]),
            width="stretch",
        )
    with right:
        st.markdown(f"**Per-Label Confusion Matrices (`[TN, FP] / [FN, TP]`) — {selected['display_name']}**")
        cm_cols = st.columns(2)
        for idx, cat in enumerate(DEFECT_CATEGORIES):
            cm = selected["metrics"]["per_class"][cat]["confusion_matrix"]
            cm_df = pd.DataFrame(cm, index=["True 0", "True 1"], columns=["Pred 0", "Pred 1"])
            with cm_cols[idx % 2]:
                st.caption(CATEGORY_SHORT_NAMES.get(cat, cat))
                st.dataframe(cm_df, width="stretch")

    ab_path = RESULTS_DIR / "ablation_results.json"
    if ab_path.exists():
        st.divider()
        st.subheader("3. Ablation Study (E1–E5)")
        ab = json.loads(ab_path.read_text(encoding="utf-8"))
        st.dataframe(pd.DataFrame(ab["table"]), width="stretch", hide_index=True)
        st.plotly_chart(plot_ablation_bars(ab["table"]), width="stretch")
