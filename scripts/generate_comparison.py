"""Generate publication-quality evaluation, EDA, and ablation plots from saved experiment JSONs."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CATEGORY_SHORT_NAMES, DEFECT_CATEGORIES, PLOTS_DIR, PROCESSED_DATA_DIR, RESULTS_DIR


def _plot_eda(summary_path: Path, plots_dir: Path) -> None:
    if not summary_path.exists():
        return
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    cats = DEFECT_CATEGORIES
    short = [CATEGORY_SHORT_NAMES[c] for c in cats]
    train_c = [summary["train_audit"]["category_counts"][c] for c in cats]
    val_c = [summary["val_audit"]["category_counts"][c] for c in cats]
    test_c = [summary["test_audit"]["category_counts"][c] for c in cats]

    x = np.arange(len(cats))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(x - w, train_c, width=w, label="Train (70%)", color="#2563eb")
    ax.bar(x, val_c, width=w, label="Validation (15%)", color="#0ea5e9")
    ax.bar(x + w, test_c, width=w, label="Test (15%)", color="#10b981")
    ax.set_xticks(x)
    ax.set_xticklabels(short, rotation=18, ha="right")
    ax.set_ylabel("Sample Count")
    ax.set_title("MANUFACTURING_DEFECT_DETECTION Dataset Distribution by Defect Category & Split")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(plots_dir / "dataset_distribution.png", dpi=180)
    plt.close(fig)


def _plot_model_comparison(comp_path: Path, plots_dir: Path) -> None:
    if not comp_path.exists():
        return
    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    rows = comp["comparison_table"]
    models = [r["Model"] for r in rows]
    macro_f1 = [r["Macro F1"] for r in rows]
    micro_f1 = [r["Micro F1"] for r in rows]
    macro_p = [r["Macro Precision"] for r in rows]
    macro_r = [r["Macro Recall"] for r in rows]

    x = np.arange(len(models))
    w = 0.2
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - 1.5 * w, macro_p, width=w, label="Macro Precision", color="#64748b")
    ax.bar(x - 0.5 * w, macro_r, width=w, label="Macro Recall", color="#0ea5e9")
    ax.bar(x + 0.5 * w, macro_f1, width=w, label="Macro F1", color="#2563eb")
    ax.bar(x + 1.5 * w, micro_f1, width=w, label="Micro F1", color="#10b981")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Score")
    ax.set_title("Test-Set Performance Comparison Across All Models")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(plots_dir / "model_comparison_metrics.png", dpi=180)
    plt.close(fig)

    # PR curves for proposed model vs baselines (averaged / per-class for proposed)
    prop = comp["models"]["manufacturesense_dl"]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for cat in DEFECT_CATEGORIES:
        curve = prop["pr_curves"][cat]
        ax.plot(curve["recall"], curve["precision"], lw=2, label=f"{CATEGORY_SHORT_NAMES[cat]} (AP={curve['ap']:.2f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("MANUFACTURING_DEFECT_DETECTION Per-Class Precision-Recall Curves (Test Set)")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(plots_dir / "pr_curves_proposed.png", dpi=180)
    plt.close(fig)

    # Per-label confusion matrices for MANUFACTURING_DEFECT_DETECTION (2x3 grid)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for idx, cat in enumerate(DEFECT_CATEGORIES):
        ax = axes[idx // 3][idx % 3]
        cm = np.array(prop["metrics"]["per_class"][cat]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        for r in range(2):
            for c in range(2):
                ax.text(c, r, str(cm[r, c]), ha="center", va="center", color="black", fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"])
        ax.set_yticklabels(["True 0", "True 1"])
        ax.set_title(CATEGORY_SHORT_NAMES[cat], fontsize=10)
    plt.suptitle("MANUFACTURING_DEFECT_DETECTION Per-Category Confusion Matrices (Test Set)")
    plt.tight_layout()
    plt.savefig(plots_dir / "confusion_matrices_proposed.png", dpi=180)
    plt.close(fig)


def _plot_ablation(ab_path: Path, plots_dir: Path) -> None:
    if not ab_path.exists():
        return
    ab = json.loads(ab_path.read_text(encoding="utf-8"))
    rows = ab["table"]
    names = [r["Experiment"] for r in rows]
    macro_f1 = [r["Macro F1"] for r in rows]
    micro_f1 = [r["Micro F1"] for r in rows]

    x = np.arange(len(names))
    w = 0.32
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.bar(x - w / 2, macro_f1, width=w, label="Macro F1", color="#2563eb")
    ax.bar(x + w / 2, micro_f1, width=w, label="Micro F1", color="#10b981")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("F1 Score")
    ax.set_title("Ablation Study (E1–E5): Impact of Proposed Components")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(plots_dir / "ablation_study.png", dpi=180)
    plt.close(fig)


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    _plot_eda(PROCESSED_DATA_DIR / "dataset_summary.json", PLOTS_DIR)
    _plot_model_comparison(RESULTS_DIR / "comparison_summary.json", PLOTS_DIR)
    _plot_ablation(RESULTS_DIR / "ablation_results.json", PLOTS_DIR)
    print(f"Generated plots in {PLOTS_DIR}")


if __name__ == "__main__":
    main()
