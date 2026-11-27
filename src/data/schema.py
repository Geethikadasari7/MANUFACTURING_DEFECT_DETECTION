"""Dataset schema validation, label encoding, and duplicate detection."""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import (
    ALL_SEVERITY_LABELS,
    DATASET_COLUMNS,
    DEFECT_CATEGORIES,
    DEFECT_PRESENT_VALUES,
)


def normalize_for_dedup(text: str) -> str:
    """Normalize text for exact and near-duplicate checks."""
    if not isinstance(text, str):
        return ""
    norm = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return re.sub(r"\s+", " ", norm).strip()


def encode_defect_labels(label_str: str) -> np.ndarray:
    """Convert semicolon/pipe-delimited defect category string into a 6-dim binary vector."""
    vec = np.zeros(len(DEFECT_CATEGORIES), dtype=np.int64)
    if not isinstance(label_str, str) or not label_str.strip():
        return vec
    cleaned = label_str.strip()
    if cleaned.lower() in {"none", "normal", "no defect", "no_defect", "unknown", "nan"}:
        return vec
    parts = [p.strip() for p in re.split(r"[;|]", cleaned) if p.strip()]
    for part in parts:
        if part in DEFECT_CATEGORIES:
            vec[DEFECT_CATEGORIES.index(part)] = 1
        elif part.lower() in {"none", "normal", "no defect", "no_defect", "unknown"}:
            continue
        else:
            raise ValueError(f"Unknown defect category label: '{part}'")
    return vec


def decode_defect_labels(binary_vec: np.ndarray | List[int]) -> List[str]:
    """Convert a 6-dim binary vector back to category names."""
    return [cat for cat, val in zip(DEFECT_CATEGORIES, binary_vec) if int(val) == 1]


def validate_dataset(df: pd.DataFrame) -> Dict[str, object]:
    """Validate dataset integrity and return structured audit summary.

    Raises ValueError on critical schema or label integrity violations.
    """
    missing_cols = [c for c in DATASET_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")

    if len(df) == 0:
        raise ValueError("Dataset is empty.")

    # Check null values in critical columns (defect_labels may read as NaN from CSV when 'None')
    critical_cols = ["sample_id", "text", "defect_present", "severity", "annotation_source"]
    null_counts = {c: int(df[c].isna().sum()) for c in critical_cols}
    if any(v > 0 for v in null_counts.values()):
        raise ValueError(f"Null values found in critical columns: {null_counts}")

    # Check empty texts
    empty_texts = int((df["text"].astype(str).str.strip() == "").sum())
    if empty_texts > 0:
        raise ValueError(f"Found {empty_texts} rows with empty text.")

    # Check unique sample_id
    dup_ids = int(df["sample_id"].duplicated().sum())
    if dup_ids > 0:
        raise ValueError(f"Found {dup_ids} duplicate sample_id values.")

    # Validate defect_present and severity enums
    invalid_present = sorted(set(df["defect_present"].unique()) - set(DEFECT_PRESENT_VALUES))
    if invalid_present:
        raise ValueError(f"Invalid defect_present values: {invalid_present}")

    invalid_sev = sorted(set(df["severity"].unique()) - set(ALL_SEVERITY_LABELS))
    if invalid_sev:
        raise ValueError(f"Invalid severity values: {invalid_sev}")

    # Validate label mappings & consistency with defect_present
    label_matrix = np.vstack([encode_defect_labels(val) for val in df["defect_labels"]])
    for idx, (present, row_vec) in enumerate(zip(df["defect_present"], label_matrix)):
        num_labels = int(row_vec.sum())
        if present == "Yes" and num_labels == 0:
            raise ValueError(f"Row {idx} ({df.iloc[idx]['sample_id']}) has defect_present='Yes' but 0 defect_labels.")
        if present in {"No", "Unknown"} and num_labels > 0:
            raise ValueError(
                f"Row {idx} ({df.iloc[idx]['sample_id']}) has defect_present='{present}' but non-empty defect_labels."
            )

    # Check exact normalized duplicates
    norm_texts = df["text"].map(normalize_for_dedup)
    dup_texts = int(norm_texts.duplicated().sum())
    if dup_texts > 0:
        raise ValueError(f"Found {dup_texts} duplicate normalized text records.")

    label_counts = {cat: int(label_matrix[:, i].sum()) for i, cat in enumerate(DEFECT_CATEGORIES)}
    return {
        "total_samples": int(len(df)),
        "defect_present_counts": df["defect_present"].value_counts().to_dict(),
        "severity_counts": df["severity"].value_counts().to_dict(),
        "category_counts": label_counts,
        "multi_label_count": int((label_matrix.sum(axis=1) > 1).sum()),
        "source_counts": df["annotation_source"].value_counts().to_dict(),
    }
