"""Plotly chart builders for MANUFACTURING_DEFECT_DETECTION dashboard and model comparison."""

from __future__ import annotations

from typing import Dict, List

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

from src.config import CATEGORY_SHORT_NAMES, DEFECT_CATEGORIES


def plot_category_distribution(category_counts: Dict[str, int], title: str = "Defect Category Distribution") -> go.Figure:
    rows = [
        {"Category": CATEGORY_SHORT_NAMES.get(c, c), "Count": int(category_counts.get(c, 0))}
        for c in DEFECT_CATEGORIES
    ]
    df = pd.DataFrame(rows)
    fig = px.bar(
        df,
        x="Category",
        y="Count",
        color="Count",
        color_continuous_scale="Blues",
        title=title,
        text="Count",
    )
    fig.update_layout(showlegend=False, coloraxis_showscale=False, height=360, margin=dict(t=45, b=20, l=20, r=20))
    fig.update_traces(textposition="outside")
    return fig


def plot_probability_bars(category_probs: Dict[str, float], thresholds: Dict[str, float]) -> go.Figure:
    rows = []
    for cat in DEFECT_CATEGORIES:
        prob = float(category_probs.get(cat, 0.0))
        thr = float(thresholds.get(cat, 0.5))
        rows.append(
            {
                "Category": CATEGORY_SHORT_NAMES.get(cat, cat),
                "Confidence": round(prob * 100, 1),
                "Status": "Detected" if prob >= thr else "Below Threshold",
            }
        )
    df = pd.DataFrame(rows)
    fig = px.bar(
        df,
        x="Confidence",
        y="Category",
        orientation="h",
        color="Status",
        color_discrete_map={"Detected": "#dc2626", "Below Threshold": "#64748b"},
        text="Confidence",
        title="Model Confidence by Defect Category (%)",
    )
    fig.update_layout(
        xaxis_range=[0, 108],
        yaxis={"categoryorder": "total ascending"},
        height=320,
        margin=dict(t=45, b=20, l=20, r=20),
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    return fig


def plot_model_f1_comparison(comp_rows: List[Dict[str, object]]) -> go.Figure:
    df = pd.DataFrame(comp_rows)
    melted = df.melt(
        id_vars=["Model"],
        value_vars=["Macro F1", "Micro F1", "Weighted F1"],
        var_name="Metric",
        value_name="Score",
    )
    fig = px.bar(
        melted,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        title="Model F1 Comparison (Test Set)",
        color_discrete_sequence=["#2563eb", "#10b981", "#0ea5e9"],
    )
    fig.update_layout(yaxis_range=[0, 1.05], height=380, margin=dict(t=45, b=20, l=20, r=20))
    return fig


def plot_precision_recall_bars(comp_rows: List[Dict[str, object]]) -> go.Figure:
    df = pd.DataFrame(comp_rows)
    melted = df.melt(
        id_vars=["Model"],
        value_vars=["Macro Precision", "Macro Recall"],
        var_name="Metric",
        value_name="Score",
    )
    fig = px.bar(
        melted,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        title="Macro Precision vs. Macro Recall (Test Set)",
        color_discrete_sequence=["#6366f1", "#f59e0b"],
    )
    fig.update_layout(yaxis_range=[0, 1.05], height=380, margin=dict(t=45, b=20, l=20, r=20))
    return fig


def plot_pr_curves_interactive(pr_curves: Dict[str, Dict[str, object]], model_label: str) -> go.Figure:
    fig = go.Figure()
    for cat in DEFECT_CATEGORIES:
        c = pr_curves.get(cat, {})
        if not c:
            continue
        fig.add_trace(
            go.Scatter(
                x=c["recall"],
                y=c["precision"],
                mode="lines",
                name=f"{CATEGORY_SHORT_NAMES.get(cat, cat)} (AP={c['ap']:.2f})",
                line=dict(width=2.2),
            )
        )
    fig.update_layout(
        title=f"Precision-Recall Curves — {model_label}",
        xaxis_title="Recall",
        yaxis_title="Precision",
        xaxis_range=[0, 1.02],
        yaxis_range=[0, 1.05],
        height=400,
        margin=dict(t=45, b=30, l=30, r=20),
    )
    return fig


def plot_ablation_bars(ab_rows: List[Dict[str, object]]) -> go.Figure:
    df = pd.DataFrame(ab_rows)
    melted = df.melt(
        id_vars=["Configuration"],
        value_vars=["Macro F1", "Micro F1", "Macro Recall"],
        var_name="Metric",
        value_name="Score",
    )
    fig = px.bar(
        melted,
        x="Configuration",
        y="Score",
        color="Metric",
        barmode="group",
        title="Ablation Study (E1–E5) Performance",
        color_discrete_sequence=["#2563eb", "#10b981", "#f59e0b"],
    )
    fig.update_layout(yaxis_range=[0, 1.05], height=380, xaxis_tickangle=-15)
    return fig
