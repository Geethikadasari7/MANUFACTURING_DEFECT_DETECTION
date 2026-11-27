"""Train Model A (TF-IDF + Logistic Regression) and Model B (TF-IDF + Linear SVM)."""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import BASELINES_DIR, PROCESSED_DATA_DIR, RANDOM_SEED, RESULTS_DIR
from src.training.train_baselines import train_and_evaluate_baseline


def main() -> None:
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DATA_DIR / "val.csv")
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test.csv")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    for model_type in ["logistic_regression", "linear_svm"]:
        res = train_and_evaluate_baseline(
            model_type=model_type,
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            output_dir=BASELINES_DIR,
            seed=RANDOM_SEED,
        )
        res_clean = {k: v for k, v in res.items() if k != "test_probs"}
        summary[model_type] = res_clean
        with open(RESULTS_DIR / f"{model_type}_results.json", "w", encoding="utf-8") as f:
            json.dump(res_clean, f, indent=2)
        print(
            f"[{res['display_name']}] Macro F1={res['test_metrics']['macro_f1']:.4f} | "
            f"Micro F1={res['test_metrics']['micro_f1']:.4f} | "
            f"Latency={res['inference_ms_per_sample']:.3f} ms/sample"
        )


if __name__ == "__main__":
    main()
