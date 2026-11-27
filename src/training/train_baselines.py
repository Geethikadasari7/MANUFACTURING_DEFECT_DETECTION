"""Training pipeline for Model A (TF-IDF + Logistic Regression) and Model B (TF-IDF + Linear SVM)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from src.config import BASELINES_DIR, DEFECT_CATEGORIES, PROCESSED_DATA_DIR, RANDOM_SEED
from src.data.schema import encode_defect_labels
from src.evaluation.metrics import (
    compute_multilabel_metrics,
    compute_pr_curves,
    measure_model_size_mb,
    optimize_thresholds,
)
from src.models.baselines import TfidfBaselineModel


def train_and_evaluate_baseline(
    model_type: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path = BASELINES_DIR,
    seed: int = RANDOM_SEED,
) -> Dict[str, object]:
    """Train a TF-IDF baseline, tune thresholds on validation, and evaluate on test."""
    y_train = np.vstack([encode_defect_labels(v) for v in train_df["defect_labels"]])
    y_val = np.vstack([encode_defect_labels(v) for v in val_df["defect_labels"]])
    y_test = np.vstack([encode_defect_labels(v) for v in test_df["defect_labels"]])

    model = TfidfBaselineModel(model_type=model_type, seed=seed)
    train_sec = model.fit(train_df["text"].tolist(), y_train)

    val_probs = model.predict_proba(val_df["text"].tolist())
    thresholds = optimize_thresholds(y_val, val_probs)
    model.thresholds = thresholds

    val_metrics = compute_multilabel_metrics(y_val, val_probs, thresholds=thresholds)

    t0 = time.perf_counter()
    test_probs = model.predict_proba(test_df["text"].tolist())
    infer_total_sec = float(time.perf_counter() - t0)
    infer_ms_per_sample = (infer_total_sec * 1000.0) / max(len(test_df), 1)

    test_metrics = compute_multilabel_metrics(y_test, test_probs, thresholds=thresholds)
    pr_curves = compute_pr_curves(y_test, test_probs)

    artifact_path = model.save(
        output_dir,
        metadata={
            "model_name": model_type,
            "seed": seed,
            "train_samples": int(len(train_df)),
            "val_samples": int(len(val_df)),
            "test_samples": int(len(test_df)),
            "train_duration_sec": round(train_sec, 3),
            "thresholds": thresholds,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        },
    )
    size_mb = measure_model_size_mb(artifact_path)

    return {
        "model_key": model_type,
        "display_name": (
            "TF-IDF + Logistic Regression"
            if model_type == "logistic_regression"
            else "TF-IDF + Linear SVM"
        ),
        "seed": seed,
        "config": {
            "max_features": model.max_features,
            "ngram_range": list(model.ngram_range),
            "c_value": model.c_value,
            "class_weight": "balanced",
        },
        "train_duration_sec": round(train_sec, 3),
        "inference_total_sec": round(infer_total_sec, 4),
        "inference_ms_per_sample": round(infer_ms_per_sample, 4),
        "model_size_mb": size_mb,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "pr_curves": pr_curves,
        "test_probs": test_probs,
    }
