"""Run ablation experiments E1-E5 for MANUFACTURING_DEFECT_DETECTION on identical train/val/test splits."""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import PROCESSED_DATA_DIR, PROPOSED_MODEL_DIR, RANDOM_SEED, RESULTS_DIR
from src.training.train_proposed import train_and_evaluate_proposed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-seq-length", type=int, default=128)
    args = parser.parse_args()

    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DATA_DIR / "val.csv")
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test.csv")

    ablations = [
        {
            "id": "E1",
            "name": "E1: Base DistilBERT",
            "use_class_weights": False,
            "use_augmentation": False,
            "use_multitask": False,
            "optimize_thr": False,
        },
        {
            "id": "E2",
            "name": "E2: DistilBERT + Class Weighting",
            "use_class_weights": True,
            "use_augmentation": False,
            "use_multitask": False,
            "optimize_thr": True,
        },
        {
            "id": "E3",
            "name": "E3: DistilBERT + Domain Augmentation",
            "use_class_weights": False,
            "use_augmentation": True,
            "use_multitask": False,
            "optimize_thr": True,
        },
        {
            "id": "E4",
            "name": "E4: DistilBERT + Multi-Task Learning",
            "use_class_weights": False,
            "use_augmentation": False,
            "use_multitask": True,
            "optimize_thr": True,
        },
        {
            "id": "E5",
            "name": "E5: Complete MANUFACTURING_DEFECT_DETECTION",
            "use_class_weights": True,
            "use_augmentation": True,
            "use_multitask": True,
            "optimize_thr": True,
        },
    ]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []
    details: Dict[str, object] = {}

    for ab in ablations:
        save_dir = PROPOSED_MODEL_DIR / f"ablation_{ab['id'].lower()}"
        res = train_and_evaluate_proposed(
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            output_dir=save_dir,
            experiment_name=ab["name"],
            seed=RANDOM_SEED,
            epochs=args.epochs,
            batch_size=args.batch_size,
            max_seq_length=args.max_seq_length,
            use_class_weights=ab["use_class_weights"],
            use_augmentation=ab["use_augmentation"],
            use_multitask=ab["use_multitask"],
            optimize_thr=ab["optimize_thr"],
            save_artifacts=(ab["id"] == "E5"),
        )
        m = res["test_metrics"]
        per_cls_recall = {
            cat: round(vals["recall"], 4) for cat, vals in m["per_class"].items()
        }
        row = {
            "Experiment": ab["id"],
            "Configuration": ab["name"],
            "Macro F1": round(m["macro_f1"], 4),
            "Micro F1": round(m["micro_f1"], 4),
            "Macro Recall": round(m["macro_recall"], 4),
            "Hamming Loss": round(m["hamming_loss"], 4),
            "Inference (ms/sample)": round(res["inference_ms_per_sample"], 3),
            "Train Time (s)": round(res["train_duration_sec"], 1),
        }
        rows.append(row)
        details[ab["id"]] = {
            **row,
            "per_class_recall": per_cls_recall,
            "severity_metrics": res["severity_metrics"],
        }
        print(f"[{ab['name']}] Macro F1={row['Macro F1']} | Micro F1={row['Micro F1']} | Macro Recall={row['Macro Recall']}")

    ab_df = pd.DataFrame(rows)
    ab_df.to_csv(RESULTS_DIR / "ablation_table.csv", index=False)
    with open(RESULTS_DIR / "ablation_results.json", "w", encoding="utf-8") as f:
        json.dump({"table": rows, "details": details}, f, indent=2)

    print("=== Ablation Summary ===")
    print(ab_df.to_string(index=False))


if __name__ == "__main__":
    main()
