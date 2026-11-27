"""Phase 3: Evaluate all 4 trained models on the independent external dataset (zero tuning)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DEFECT_CATEGORIES, RESULTS_DIR
from src.data.schema import encode_defect_labels
from src.evaluation.metrics import compute_multilabel_metrics
from src.inference.predictor import ManufactureSensePredictor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", type=str, default="v1", help="Output tag (e.g., v1 or v2)")
    args = parser.parse_args()

    ext_df = pd.read_csv("data/external/external_manufacturing_eval.csv", keep_default_na=False)
    y_true = np.vstack([encode_defect_labels(v) for v in ext_df["defect_labels"]])
    texts = ext_df["text"].tolist()

    model_specs = [
        ("logistic_regression", "Logistic Regression"),
        ("linear_svm", "Linear SVM"),
        ("bilstm", "BiLSTM"),
        ("manufacturesense_dl", "MANUFACTURING_DEFECT_DETECTION"),
    ]

    rows = []
    details = {}
    for key, label in model_specs:
        predictor = ManufactureSensePredictor(model_key=key)
        t0 = time.perf_counter()
        probs, _ = predictor.predict_proba_batch(texts)
        elapsed_ms = (float(time.perf_counter() - t0) * 1000.0) / max(len(texts), 1)
        thr = [predictor.thresholds[c] for c in DEFECT_CATEGORIES]
        metrics = compute_multilabel_metrics(y_true, probs, thresholds=thr)

        rows.append({
            "Model": label,
            "Macro Precision": round(metrics["macro_precision"], 4),
            "Macro Recall": round(metrics["macro_recall"], 4),
            "Macro F1": round(metrics["macro_f1"], 4),
            "Micro F1": round(metrics["micro_f1"], 4),
            "Weighted F1": round(metrics["weighted_f1"], 4),
            "Exact Match Acc": round(metrics["exact_match_accuracy"], 4),
            "Hamming Loss": round(metrics["hamming_loss"], 4),
            "Latency (ms/sample)": round(elapsed_ms, 3),
        })
        details[key] = {
            "display_name": label,
            "latency_ms": round(elapsed_ms, 3),
            "metrics": metrics,
        }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RESULTS_DIR / f"external_eval_{args.tag}.json"
    out_csv = RESULTS_DIR / f"external_eval_{args.tag}.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"n_samples": int(len(ext_df)), "table": rows, "models": details}, f, indent=2)

    print(f"=== External Evaluation ({args.tag}, n={len(ext_df)}) ===")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
