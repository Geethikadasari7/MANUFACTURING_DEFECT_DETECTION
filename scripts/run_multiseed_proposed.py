"""Phase 5: Train MANUFACTURING_DEFECT_DETECTION across 3 independent random seeds (42, 123, 456) on v2 splits."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DEFECT_CATEGORIES, EVAL_SEEDS, PROCESSED_DATA_DIR, PROPOSED_MODEL_DIR, RESULTS_DIR
from src.training.train_proposed import train_and_evaluate_proposed


def main() -> None:
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DATA_DIR / "val.csv")
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test.csv")

    seed_results = []
    out_json = RESULTS_DIR / "multiseed_proposed_v2.json"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for seed in EVAL_SEEDS:
        is_primary = (seed == 42)
        target_dir = (
            PROPOSED_MODEL_DIR / "manufacturesense_dl"
            if is_primary
            else PROPOSED_MODEL_DIR / f"manufacturesense_dl_seed{seed}"
        )
        res = train_and_evaluate_proposed(
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            output_dir=target_dir,
            experiment_name=f"MANUFACTURING_DEFECT_DETECTION (seed={seed})",
            seed=seed,
            epochs=4,
            batch_size=16,
            lr=3e-5,
            max_seq_length=96,
            use_class_weights=True,
            use_augmentation=True,
            use_multitask=True,
            optimize_thr=True,
            save_artifacts=True,
        )
        clean = {k: v for k, v in res.items() if k != "test_probs"}
        if is_primary:
            with open(RESULTS_DIR / "manufacturesense_dl_results.json", "w", encoding="utf-8") as f:
                json.dump(clean, f, indent=2)
        seed_results.append(clean)

        # Save incremental progress after each seed
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump({"seeds": EVAL_SEEDS, "runs": seed_results}, f, indent=2)

    macros = [r["test_metrics"]["macro_f1"] for r in seed_results]
    micros = [r["test_metrics"]["micro_f1"] for r in seed_results]
    weighted = [r["test_metrics"]["weighted_f1"] for r in seed_results]
    sev_accs = [r["severity_metrics"]["accuracy"] for r in seed_results]
    durs = [r["train_duration_sec"] for r in seed_results]
    lats = [r["inference_ms_per_sample"] for r in seed_results]
    sizes = [r["model_size_mb"] for r in seed_results]

    per_class_agg = {}
    for cat in DEFECT_CATEGORIES:
        ps = [r["test_metrics"]["per_class"][cat]["precision"] for r in seed_results]
        rs = [r["test_metrics"]["per_class"][cat]["recall"] for r in seed_results]
        fs = [r["test_metrics"]["per_class"][cat]["f1"] for r in seed_results]
        per_class_agg[cat] = {
            "precision_mean": float(np.mean(ps)),
            "precision_std": float(np.std(ps)),
            "recall_mean": float(np.mean(rs)),
            "recall_std": float(np.std(rs)),
            "f1_mean": float(np.mean(fs)),
            "f1_std": float(np.std(fs)),
        }

    summary = {
        "seeds": EVAL_SEEDS,
        "macro_f1_mean": float(np.mean(macros)),
        "macro_f1_std": float(np.std(macros)),
        "micro_f1_mean": float(np.mean(micros)),
        "micro_f1_std": float(np.std(micros)),
        "weighted_f1_mean": float(np.mean(weighted)),
        "weighted_f1_std": float(np.std(weighted)),
        "severity_acc_mean": float(np.mean(sev_accs)),
        "severity_acc_std": float(np.std(sev_accs)),
        "train_duration_sec_mean": float(np.mean(durs)),
        "inference_ms_mean": float(np.mean(lats)),
        "model_size_mb": float(sizes[0]),
        "per_class_summary": per_class_agg,
        "runs": seed_results,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== 3-Seed MANUFACTURING_DEFECT_DETECTION Summary (v2) ===")
    print(f"Macro F1: {summary['macro_f1_mean']:.4f} +/- {summary['macro_f1_std']:.4f}")
    print(f"Micro F1: {summary['micro_f1_mean']:.4f} +/- {summary['micro_f1_std']:.4f}")
    print(f"Severity Acc: {summary['severity_acc_mean']:.4f} +/- {summary['severity_acc_std']:.4f}")


if __name__ == "__main__":
    main()
