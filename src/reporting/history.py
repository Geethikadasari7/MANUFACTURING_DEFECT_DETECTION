"""Persistent CSV storage for inspection history and dashboard analytics."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional

import pandas as pd

from src.config import DEFECT_CATEGORIES, HISTORY_CSV_PATH

if TYPE_CHECKING:
    from src.inference.predictor import DocumentAnalysisResult

HISTORY_COLUMNS = [
    "timestamp_utc",
    "source_kind",
    "source_ref",
    "product_name",
    "manufacturing_stage",
    "machine",
    "model_used",
    "defect_present",
    "finding_type",
    "predicted_categories",
    "severity",
    "max_confidence",
    "category_probabilities_json",
    "evidence_summary",
    "explanation",
    "inference_ms",
]


def load_history(history_path: Path = HISTORY_CSV_PATH) -> pd.DataFrame:
    """Load inspection history CSV, returning an empty DataFrame with schema if absent."""
    p = Path(history_path)
    if not p.exists():
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    df = pd.read_csv(p)
    for col in HISTORY_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[HISTORY_COLUMNS]


def append_history_entry(
    result: DocumentAnalysisResult,
    source_kind: str,
    source_ref: str,
    product_name: str = "",
    manufacturing_stage: str = "",
    machine: str = "",
    history_path: Path = HISTORY_CSV_PATH,
) -> pd.DataFrame:
    """Append an inspection analysis result to persistent CSV history."""
    p = Path(history_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df = load_history(p)

    max_conf = (
        max(result.category_probabilities.get(c, 0.0) for c in result.predicted_categories)
        if result.predicted_categories
        else max(result.category_probabilities.values(), default=0.0)
    )
    ev_summary = " | ".join(
        f"{e.get('category', '')}: {e.get('span', '')}" for e in result.evidence[:4]
    )

    new_row = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "source_kind": source_kind,
        "source_ref": source_ref[:220],
        "product_name": product_name,
        "manufacturing_stage": manufacturing_stage,
        "machine": machine,
        "model_used": result.model_name,
        "defect_present": result.defect_present,
        "finding_type": result.finding_type,
        "predicted_categories": "; ".join(result.predicted_categories) if result.predicted_categories else "Normal / None",
        "severity": result.severity,
        "max_confidence": round(float(max_conf), 4),
        "category_probabilities_json": json.dumps(result.category_probabilities),
        "evidence_summary": ev_summary,
        "explanation": result.explanation,
        "inference_ms": result.total_inference_ms,
    }
    updated = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    updated.to_csv(p, index=False)
    return updated


def clear_history(history_path: Path = HISTORY_CSV_PATH) -> None:
    """Reset inspection history CSV."""
    p = Path(history_path)
    if p.exists():
        p.unlink()


def get_dashboard_summary(history_path: Path = HISTORY_CSV_PATH) -> Dict[str, object]:
    """Compute summary KPIs and category distribution from saved inspection history."""
    df = load_history(history_path)
    total = int(len(df))
    if total == 0:
        return {
            "total_reports": 0,
            "defect_reports": 0,
            "normal_reports": 0,
            "uncertain_reports": 0,
            "most_frequent_defect": "N/A",
            "category_counts": {c: 0 for c in DEFECT_CATEGORIES},
            "recent_df": df,
        }

    defect_reports = int((df["defect_present"] == "Yes").sum())
    normal_reports = int((df["defect_present"] == "No").sum())
    uncertain_reports = int((df["defect_present"] == "Uncertain").sum())

    cat_counter: Counter[str] = Counter()
    for val in df["predicted_categories"].dropna():
        for part in str(val).split(";"):
            clean = part.strip()
            if clean in DEFECT_CATEGORIES:
                cat_counter[clean] += 1

    most_freq = cat_counter.most_common(1)[0][0] if cat_counter else "None"
    counts_dict = {c: int(cat_counter.get(c, 0)) for c in DEFECT_CATEGORIES}
    return {
        "total_reports": total,
        "defect_reports": defect_reports,
        "normal_reports": normal_reports,
        "uncertain_reports": uncertain_reports,
        "most_frequent_defect": most_freq,
        "category_counts": counts_dict,
        "recent_df": df.iloc[::-1].reset_index(drop=True),
    }
