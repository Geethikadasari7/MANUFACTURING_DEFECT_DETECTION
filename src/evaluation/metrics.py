"""Comprehensive multi-label and severity evaluation metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    hamming_loss,
    multilabel_confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
)

from src.config import DEFECT_CATEGORIES, SEVERITY_LABELS


def optimize_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    grid: Optional[Sequence[float]] = None,
    reg_lambda: float = 0.025,
) -> List[float]:
    """Select regularized per-class probability thresholds on validation data to maximize F1.

    Bounds thresholds to [0.35, 0.65] with gentle regularization toward 0.50 to prevent
    validation overfitting on minority classes from collapsing recall under domain shift.
    """
    if grid is None:
        grid = np.linspace(0.35, 0.65, 13)

    thresholds: List[float] = []
    for c in range(y_true.shape[1]):
        best_t = 0.50
        best_obj = -1e9
        yt = y_true[:, c]
        yp = y_prob[:, c]
        if yt.sum() == 0:
            thresholds.append(0.50)
            continue
        for t in grid:
            preds = (yp >= t).astype(int)
            score = f1_score(yt, preds, zero_division=0)
            obj = score - reg_lambda * abs(float(t) - 0.50)
            if obj > best_obj + 1e-9 or (abs(obj - best_obj) <= 1e-9 and abs(t - 0.5) < abs(best_t - 0.5)):
                best_obj = obj
                best_t = float(round(float(t), 4))
        thresholds.append(best_t)
    return thresholds


def apply_thresholds(y_prob: np.ndarray, thresholds: Sequence[float]) -> np.ndarray:
    """Convert probability matrix (N, C) to binary predictions using per-class thresholds."""
    thr = np.asarray(thresholds, dtype=np.float32).reshape(1, -1)
    return (y_prob >= thr).astype(np.int64)


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Optional[Sequence[float]] = None,
    label_names: Sequence[str] = DEFECT_CATEGORIES,
) -> Dict[str, object]:
    """Compute complete multi-label classification metrics and per-label confusion matrices."""
    if thresholds is None:
        thresholds = [0.5] * len(label_names)
    y_pred = apply_thresholds(y_prob, thresholds)

    h_loss = float(hamming_loss(y_true, y_pred))
    exact_match_acc = float(accuracy_score(y_true, y_pred))
    label_wise_acc = float(1.0 - h_loss)

    macro_p = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    micro_p = float(precision_score(y_true, y_pred, average="micro", zero_division=0))
    micro_r = float(recall_score(y_true, y_pred, average="micro", zero_division=0))
    micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))

    weighted_p = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    weighted_r = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    per_class_p = precision_score(y_true, y_pred, average=None, zero_division=0)
    per_class_r = recall_score(y_true, y_pred, average=None, zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    mcm = multilabel_confusion_matrix(y_true, y_pred)

    per_class: Dict[str, Dict[str, float | int | List[List[int]]]] = {}
    for idx, name in enumerate(label_names):
        ap = (
            float(average_precision_score(y_true[:, idx], y_prob[:, idx]))
            if y_true[:, idx].sum() > 0
            else 0.0
        )
        per_class[name] = {
            "precision": float(per_class_p[idx]),
            "recall": float(per_class_r[idx]),
            "f1": float(per_class_f1[idx]),
            "average_precision": ap,
            "support": int(y_true[:, idx].sum()),
            "threshold": float(thresholds[idx]),
            "confusion_matrix": mcm[idx].tolist(),  # [[TN, FP], [FN, TP]]
        }

    return {
        "exact_match_accuracy": exact_match_acc,
        "label_wise_accuracy": label_wise_acc,
        "hamming_loss": h_loss,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "micro_f1": micro_f1,
        "weighted_precision": weighted_p,
        "weighted_recall": weighted_r,
        "weighted_f1": weighted_f1,
        "thresholds": [float(t) for t in thresholds],
        "per_class": per_class,
    }


def compute_pr_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    label_names: Sequence[str] = DEFECT_CATEGORIES,
) -> Dict[str, Dict[str, List[float] | float]]:
    """Compute per-class Precision-Recall curve points and PR-AUC."""
    curves: Dict[str, Dict[str, List[float] | float]] = {}
    for idx, name in enumerate(label_names):
        if y_true[:, idx].sum() == 0:
            curves[name] = {"precision": [1.0, 0.0], "recall": [0.0, 1.0], "ap": 0.0}
            continue
        p, r, _ = precision_recall_curve(y_true[:, idx], y_prob[:, idx])
        ap = float(average_precision_score(y_true[:, idx], y_prob[:, idx]))
        # Downsample if very dense for clean JSON serialization
        step = max(1, len(p) // 60)
        curves[name] = {
            "precision": [float(x) for x in p[::step]],
            "recall": [float(x) for x in r[::step]],
            "ap": ap,
        }
    return curves


def compute_severity_metrics(y_true_sev: np.ndarray, y_pred_sev: np.ndarray) -> Dict[str, object]:
    """Compute accuracy and macro-F1 for samples with reliable severity labels (0=Low,1=Medium,2=High)."""
    valid_mask = y_true_sev >= 0
    if not np.any(valid_mask):
        return {"evaluated_samples": 0, "accuracy": 0.0, "macro_f1": 0.0}
    yt = y_true_sev[valid_mask]
    yp = y_pred_sev[valid_mask]
    return {
        "evaluated_samples": int(valid_mask.sum()),
        "accuracy": float(accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "per_class_f1": {
            lbl: float(val)
            for lbl, val in zip(
                SEVERITY_LABELS,
                f1_score(yt, yp, labels=[0, 1, 2], average=None, zero_division=0),
            )
        },
    }


def bootstrap_confidence_intervals(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Sequence[float],
    n_bootstrap: int = 500,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Compute 95% bootstrap confidence intervals for macro F1 and micro F1."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    y_pred = apply_thresholds(y_prob, thresholds)

    macro_scores = []
    micro_scores = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        macro_scores.append(f1_score(yt, yp, average="macro", zero_division=0))
        micro_scores.append(f1_score(yt, yp, average="micro", zero_division=0))

    def summarize(vals: List[float]) -> Dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "ci95_low": float(np.percentile(arr, 2.5)),
            "ci95_high": float(np.percentile(arr, 97.5)),
        }

    return {
        "macro_f1": summarize(macro_scores),
        "micro_f1": summarize(micro_scores),
    }


def measure_model_size_mb(path_or_dir: Path) -> float:
    """Measure saved model artifact size in megabytes."""
    p = Path(path_or_dir)
    if not p.exists():
        return 0.0
    if p.is_file():
        return round(p.stat().st_size / (1024 * 1024), 3)
    total = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    return round(total / (1024 * 1024), 3)
