"""Training pipeline for Model D: Proposed MANUFACTURING_DEFECT_DETECTION and Ablation Experiments."""

from __future__ import annotations

import copy
import random
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from src.config import (
    DEFAULT_BACKBONE,
    DEFECT_CATEGORIES,
    MAX_SEQ_LENGTH,
    PROPOSED_MODEL_DIR,
    RANDOM_SEED,
    SEVERITY_LABELS,
)
from src.data.augmentation import augment_training_dataframe
from src.data.schema import encode_defect_labels
from src.evaluation.metrics import (
    compute_multilabel_metrics,
    compute_pr_curves,
    compute_severity_metrics,
    measure_model_size_mb,
    optimize_thresholds,
)
from src.models.manufacturesense_dl import ManufactureSenseDL, save_proposed_bundle
from src.preprocessing.text_cleaner import clean_raw_text


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def encode_severity_targets(df: pd.DataFrame) -> np.ndarray:
    """Encode reliable severity labels (Low=0, Medium=1, High=2); Unknown/NoDefect=-100."""
    sev_map = {lbl: idx for idx, lbl in enumerate(SEVERITY_LABELS)}
    targets = []
    for present, sev in zip(df["defect_present"], df["severity"]):
        if present == "Yes" and sev in sev_map:
            targets.append(sev_map[sev])
        else:
            targets.append(-100)
    return np.asarray(targets, dtype=np.int64)


class DefectTextDataset(Dataset):
    """PyTorch Dataset returning tokenized inputs, multi-label targets, and severity targets."""

    def __init__(self, texts, y_def: np.ndarray, y_sev: np.ndarray, tokenizer, max_length: int) -> None:
        cleaned = [clean_raw_text(t) for t in texts]
        self.encodings = tokenizer(
            cleaned,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.y_def = torch.tensor(y_def, dtype=torch.float32)
        self.y_sev = torch.tensor(y_sev, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y_def)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "y_def": self.y_def[idx],
            "y_sev": self.y_sev[idx],
        }


def _compute_pos_weights(y: np.ndarray, max_weight: float = 5.0) -> torch.Tensor:
    pos = y.sum(axis=0).astype(np.float32)
    neg = (len(y) - pos).astype(np.float32)
    weights = np.where(pos > 0, neg / np.maximum(pos, 1.0), 1.0)
    return torch.tensor(np.clip(weights, 1.0, max_weight), dtype=torch.float32)


def train_and_evaluate_proposed(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path = PROPOSED_MODEL_DIR / "manufacturesense_dl",
    experiment_name: str = "MANUFACTURING_DEFECT_DETECTION",
    backbone_name: str = DEFAULT_BACKBONE,
    seed: int = RANDOM_SEED,
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 3e-5,
    weight_decay: float = 0.01,
    dropout: float = 0.25,
    max_seq_length: int = MAX_SEQ_LENGTH,
    use_class_weights: bool = True,
    use_augmentation: bool = True,
    use_multitask: bool = True,
    optimize_thr: bool = True,
    severity_loss_weight: float = 0.35,
    patience: int = 2,
    save_artifacts: bool = True,
) -> Dict[str, object]:
    """Fine-tune MANUFACTURING_DEFECT_DETECTION on train, tune on val, and evaluate on test."""
    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    eff_train_df = augment_training_dataframe(train_df, seed=seed) if use_augmentation else train_df.copy()

    y_train_def = np.vstack([encode_defect_labels(v) for v in eff_train_df["defect_labels"]])
    y_val_def = np.vstack([encode_defect_labels(v) for v in val_df["defect_labels"]])
    y_test_def = np.vstack([encode_defect_labels(v) for v in test_df["defect_labels"]])

    y_train_sev = encode_severity_targets(eff_train_df)
    y_val_sev = encode_severity_targets(val_df)
    y_test_sev = encode_severity_targets(test_df)

    tokenizer = AutoTokenizer.from_pretrained(backbone_name)

    train_ds = DefectTextDataset(eff_train_df["text"].tolist(), y_train_def, y_train_sev, tokenizer, max_seq_length)
    val_ds = DefectTextDataset(val_df["text"].tolist(), y_val_def, y_val_sev, tokenizer, max_seq_length)
    test_ds = DefectTextDataset(test_df["text"].tolist(), y_test_def, y_test_sev, tokenizer, max_seq_length)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    model = ManufactureSenseDL(
        backbone_name=backbone_name,
        num_defect_classes=len(DEFECT_CATEGORIES),
        num_severity_classes=len(SEVERITY_LABELS),
        dropout=dropout,
        pretrained=True,
    ).to(device)

    if use_class_weights:
        pos_weight = _compute_pos_weights(y_train_def).to(device)
        def_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        def_criterion = nn.BCEWithLogitsLoss()

    sev_criterion = nn.CrossEntropyLoss(ignore_index=-100)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    total_steps = max(len(train_loader) * epochs, 1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    def predict_loader(loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        model.eval()
        def_chunks, sev_chunks = [], []
        with torch.no_grad():
            for batch in loader:
                d_logits, s_logits = model(
                    batch["input_ids"].to(device),
                    batch["attention_mask"].to(device),
                )
                def_chunks.append(torch.sigmoid(d_logits).cpu().numpy())
                sev_chunks.append(torch.softmax(s_logits, dim=-1).cpu().numpy())
        return np.vstack(def_chunks), np.vstack(sev_chunks)

    best_val_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    epochs_ran = 0

    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        epochs_ran = epoch
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            y_def_b = batch["y_def"].to(device)
            y_sev_b = batch["y_sev"].to(device)

            optimizer.zero_grad()
            d_logits, s_logits = model(input_ids, attention_mask)
            loss = def_criterion(d_logits, y_def_b)

            if use_multitask and torch.any(y_sev_b >= 0):
                sev_loss = sev_criterion(s_logits, y_sev_b)
                loss = loss + severity_loss_weight * sev_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

        avg_loss = running_loss / max(len(train_loader), 1)
        val_def_probs, _ = predict_loader(val_loader)
        val_m = compute_multilabel_metrics(
            y_val_def, val_def_probs, thresholds=[0.5] * len(DEFECT_CATEGORIES)
        )
        print(
            f"[{experiment_name}] Epoch {epoch}/{epochs} | loss={avg_loss:.4f} | "
            f"val_macro_f1={val_m['macro_f1']:.4f} | val_micro_f1={val_m['micro_f1']:.4f}",
            flush=True,
        )
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = float(val_m["macro_f1"])
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[{experiment_name}] Early stopping triggered at epoch {epoch}", flush=True)
                break

    train_duration = float(time.perf_counter() - t_start)
    model.load_state_dict(best_state)

    val_def_probs, val_sev_probs = predict_loader(val_loader)
    thresholds = optimize_thresholds(y_val_def, val_def_probs) if optimize_thr else [0.5] * len(DEFECT_CATEGORIES)
    val_metrics = compute_multilabel_metrics(y_val_def, val_def_probs, thresholds=thresholds)

    t_inf = time.perf_counter()
    test_def_probs, test_sev_probs = predict_loader(test_loader)
    infer_total_sec = float(time.perf_counter() - t_inf)
    infer_ms = (infer_total_sec * 1000.0) / max(len(test_df), 1)

    test_metrics = compute_multilabel_metrics(y_test_def, test_def_probs, thresholds=thresholds)
    pr_curves = compute_pr_curves(y_test_def, test_def_probs)
    sev_metrics = compute_severity_metrics(y_test_sev, np.argmax(test_sev_probs, axis=-1))

    train_cfg = {
        "experiment_name": experiment_name,
        "backbone_name": backbone_name,
        "seed": seed,
        "epochs_configured": epochs,
        "epochs_ran": epochs_ran,
        "batch_size": batch_size,
        "learning_rate": lr,
        "weight_decay": weight_decay,
        "dropout": dropout,
        "max_seq_length": max_seq_length,
        "use_class_weights": use_class_weights,
        "use_augmentation": use_augmentation,
        "use_multitask": use_multitask,
        "optimize_thresholds": optimize_thr,
        "severity_loss_weight": severity_loss_weight if use_multitask else 0.0,
        "train_samples_effective": int(len(eff_train_df)),
        "val_samples": int(len(val_df)),
        "test_samples": int(len(test_df)),
        "device": str(device),
    }

    size_mb = 0.0
    if save_artifacts:
        save_proposed_bundle(
            output_dir=output_dir,
            model=model,
            tokenizer=tokenizer,
            model_config={"version": "1.0.0", "experiment_name": experiment_name},
            training_config=train_cfg,
            thresholds=thresholds,
            eval_metadata={
                "val_metrics": val_metrics,
                "test_metrics": test_metrics,
                "severity_metrics": sev_metrics,
                "train_duration_sec": round(train_duration, 3),
                "inference_ms_per_sample": round(infer_ms, 4),
            },
        )
        size_mb = measure_model_size_mb(output_dir)

    return {
        "model_key": "manufacturesense_dl",
        "display_name": experiment_name,
        "seed": seed,
        "config": train_cfg,
        "train_duration_sec": round(train_duration, 3),
        "inference_total_sec": round(infer_total_sec, 4),
        "inference_ms_per_sample": round(infer_ms, 4),
        "model_size_mb": size_mb,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "severity_metrics": sev_metrics,
        "pr_curves": pr_curves,
        "test_probs": test_def_probs,
    }
