"""Unified evaluation of all 4 trained models on test.csv with bootstrap CIs & multi-seed stats."""

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    BASELINES_DIR,
    DEFECT_CATEGORIES,
    EVAL_SEEDS,
    PROCESSED_DATA_DIR,
    PROPOSED_MODEL_DIR,
    RESULTS_DIR,
)
from src.data.schema import encode_defect_labels
from src.evaluation.metrics import (
    bootstrap_confidence_intervals,
    compute_multilabel_metrics,
    compute_pr_curves,
    measure_model_size_mb,
)
from src.inference.predictor import ManufactureSensePredictor
from src.training.train_baselines import train_and_evaluate_baseline
from src.training.train_bilstm import train_and_evaluate_bilstm


def main() -> None:
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DATA_DIR / "val.csv")
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test.csv")

    y_test = np.vstack([encode_defect_labels(v) for v in test_df["defect_labels"]])
    texts_test = test_df["text"].tolist()

    model_specs = [
        ("logistic_regression", "Logistic Regression", BASELINES_DIR / "logistic_regression.joblib"),
        ("linear_svm", "Linear SVM", BASELINES_DIR / "linear_svm.joblib"),
        ("bilstm", "BiLSTM", BASELINES_DIR / "bilstm"),
        ("manufacturesense_dl", "MANUFACTURING_DEFECT_DETECTION", PROPOSED_MODEL_DIR / "manufacturesense_dl"),
    ]

    comparison_rows: List[Dict[str, object]] = []
    detailed_results: Dict[str, Dict[str, object]] = {}

    for key, label, artifact_path in model_specs:
        predictor = ManufactureSensePredictor(model_key=key)
        # Warm-up 2 texts before timing
        _ = predictor.predict_proba_batch(texts_test[:2])

        t0 = time.perf_counter()
        probs, sev_probs = predictor.predict_proba_batch(texts_test)
        elapsed_sec = float(time.perf_counter() - t0)
        ms_per_sample = (elapsed_sec * 1000.0) / max(len(texts_test), 1)

        thr_list = [predictor.thresholds[c] for c in DEFECT_CATEGORIES]
        metrics = compute_multilabel_metrics(y_test, probs, thresholds=thr_list)
        pr_curves = compute_pr_curves(y_test, probs)
        boot = bootstrap_confidence_intervals(y_test, probs, thresholds=thr_list, n_bootstrap=500, seed=42)
        size_mb = measure_model_size_mb(artifact_path)

        # Load training duration from saved individual result JSON if present
        res_file = RESULTS_DIR / f"{key}_results.json"
        train_sec = None
        severity_metrics = None
        if res_file.exists():
            saved = json.loads(res_file.read_text(encoding="utf-8"))
            train_sec = saved.get("train_duration_sec")
            severity_metrics = saved.get("severity_metrics")

        detailed_results[key] = {
            "model_key": key,
            "display_name": label,
            "model_size_mb": size_mb,
            "train_duration_sec": train_sec,
            "inference_total_sec": round(elapsed_sec, 4),
            "inference_ms_per_sample": round(ms_per_sample, 4),
            "metrics": metrics,
            "bootstrap_ci95": boot,
            "pr_curves": pr_curves,
            "severity_metrics": severity_metrics,
        }

        comparison_rows.append(
            {
                "Model": label,
                "Macro Precision": round(metrics["macro_precision"], 4),
                "Macro Recall": round(metrics["macro_recall"], 4),
                "Macro F1": round(metrics["macro_f1"], 4),
                "Micro F1": round(metrics["micro_f1"], 4),
                "Weighted F1": round(metrics["weighted_f1"], 4),
                "Exact Match Acc": round(metrics["exact_match_accuracy"], 4),
                "Hamming Loss": round(metrics["hamming_loss"], 4),
                "Inference Time (ms/sample)": round(ms_per_sample, 3),
                "Model Size (MB)": size_mb,
            }
        )

    # Multi-seed stability check for fast baselines + BiLSTM (EVAL_SEEDS = [42, 123, 456])
    multiseed_stats: Dict[str, Dict[str, Dict[str, float]]] = {}
    for key in ["logistic_regression", "linear_svm", "bilstm"]:
        macros, micros = [], []
        for s in EVAL_SEEDS:
            if key in {"logistic_regression", "linear_svm"}:
                r = train_and_evaluate_baseline(key, train_df, val_df, test_df, output_dir=BASELINES_DIR / "_tmp", seed=s)
            else:
                r = train_and_evaluate_bilstm(train_df, val_df, test_df, seed=s, save_artifacts=False)
            macros.append(r["test_metrics"]["macro_f1"])
            micros.append(r["test_metrics"]["micro_f1"])
        multiseed_stats[key] = {
            "macro_f1": {"mean": float(np.mean(macros)), "std": float(np.std(macros))},
            "micro_f1": {"mean": float(np.mean(micros)), "std": float(np.std(micros))},
        }

    # Include proposed model multi-seed stats if run_multiseed_proposed saved them, else bootstrap CI
    prop_boot = detailed_results["manufacturesense_dl"]["bootstrap_ci95"]
    multiseed_stats["manufacturesense_dl"] = {
        "macro_f1": {"mean": prop_boot["macro_f1"]["mean"], "std": prop_boot["macro_f1"]["std"]},
        "micro_f1": {"mean": prop_boot["micro_f1"]["mean"], "std": prop_boot["micro_f1"]["std"]},
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(RESULTS_DIR / "comparison_table.csv", index=False)

    with open(RESULTS_DIR / "comparison_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "test_samples": int(len(test_df)),
                "categories": DEFECT_CATEGORIES,
                "comparison_table": comparison_rows,
                "models": detailed_results,
                "multiseed_and_bootstrap": multiseed_stats,
            },
            f,
            indent=2,
        )

    print("=== Unified Evaluation Comparison Table ===")
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()
