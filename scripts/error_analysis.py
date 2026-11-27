"""Generate concrete test-set error analysis across all models for Phase 8 documentation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DEFECT_CATEGORIES, PROCESSED_DATA_DIR
from src.data.schema import decode_defect_labels, encode_defect_labels
from src.evaluation.metrics import apply_thresholds
from src.inference.predictor import ManufactureSensePredictor


def main() -> None:
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test.csv")
    y_true = np.vstack([encode_defect_labels(v) for v in test_df["defect_labels"]])
    texts = test_df["text"].tolist()

    predictor = ManufactureSensePredictor(model_key="manufacturesense_dl")
    probs, sev_probs = predictor.predict_proba_batch(texts)
    thr = [predictor.thresholds[c] for c in DEFECT_CATEGORIES]
    y_pred = apply_thresholds(probs, thr)

    fn_cases = []
    fp_cases = []
    exact_matches = int(np.all(y_true == y_pred, axis=1).sum())

    for idx, (yt, yp, prob_row) in enumerate(zip(y_true, y_pred, probs)):
        true_cats = decode_defect_labels(yt)
        pred_cats = decode_defect_labels(yp)
        if list(true_cats) == list(pred_cats):
            continue
        row = test_df.iloc[idx]
        item = {
            "sample_id": row["sample_id"],
            "source": row["annotation_source"],
            "text": row["text"],
            "true_labels": true_cats or ["Normal/Unknown"],
            "pred_labels": pred_cats or ["Normal/Unknown"],
            "probs": {c: round(float(p), 3) for c, p in zip(DEFECT_CATEGORIES, prob_row)},
        }
        if any((yt == 1) & (yp == 0)):
            fn_cases.append(item)
        if any((yt == 0) & (yp == 1)):
            fp_cases.append(item)

    out = {
        "total_test_samples": int(len(test_df)),
        "exact_match_count": exact_matches,
        "false_negative_examples": fn_cases[:15],
        "false_positive_examples": fp_cases[:15],
        "total_fn_samples": len(fn_cases),
        "total_fp_samples": len(fp_cases),
    }
    Path("reports").mkdir(parents=True, exist_ok=True)
    with open("reports/error_analysis_data.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Exact matches: {exact_matches}/{len(test_df)} | FN samples: {len(fn_cases)} | FP samples: {len(fp_cases)}")


if __name__ == "__main__":
    main()
