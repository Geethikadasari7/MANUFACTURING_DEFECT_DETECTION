"""Train Model D (Proposed MANUFACTURING_DEFECT_DETECTION: Fine-tuned DistilBERT Multi-Task)."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import PROCESSED_DATA_DIR, PROPOSED_MODEL_DIR, RANDOM_SEED, RESULTS_DIR
from src.training.train_proposed import train_and_evaluate_proposed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-seq-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DATA_DIR / "val.csv")
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test.csv")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    res = train_and_evaluate_proposed(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        output_dir=PROPOSED_MODEL_DIR / "manufacturesense_dl",
        experiment_name="MANUFACTURING_DEFECT_DETECTION",
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_seq_length=args.max_seq_length,
        use_class_weights=True,
        use_augmentation=True,
        use_multitask=True,
        optimize_thr=True,
        save_artifacts=True,
    )
    res_clean = {k: v for k, v in res.items() if k != "test_probs"}
    with open(RESULTS_DIR / "manufacturesense_dl_results.json", "w", encoding="utf-8") as f:
        json.dump(res_clean, f, indent=2)

    print(
        f"[MANUFACTURING_DEFECT_DETECTION] Macro F1={res['test_metrics']['macro_f1']:.4f} | "
        f"Micro F1={res['test_metrics']['micro_f1']:.4f} | "
        f"Severity Acc={res['severity_metrics']['accuracy']:.4f} | "
        f"Latency={res['inference_ms_per_sample']:.3f} ms/sample"
    )


if __name__ == "__main__":
    main()
