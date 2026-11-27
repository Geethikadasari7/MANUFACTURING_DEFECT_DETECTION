"""Training pipeline for Model C (BiLSTM PyTorch baseline)."""

from __future__ import annotations

import copy
import random
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import BASELINES_DIR, DEFECT_CATEGORIES, RANDOM_SEED
from src.data.schema import encode_defect_labels
from src.evaluation.metrics import (
    compute_multilabel_metrics,
    compute_pr_curves,
    measure_model_size_mb,
    optimize_thresholds,
)
from src.models.bilstm import BiLSTMClassifier, WordVocabulary, save_bilstm_bundle


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_pos_weights(y: np.ndarray, max_weight: float = 6.0) -> torch.Tensor:
    pos = y.sum(axis=0).astype(np.float32)
    neg = (len(y) - pos).astype(np.float32)
    weights = np.where(pos > 0, neg / np.maximum(pos, 1.0), 1.0)
    weights = np.clip(weights, 1.0, max_weight)
    return torch.tensor(weights, dtype=torch.float32)


def train_and_evaluate_bilstm(
    train_df,
    val_df,
    test_df,
    output_dir: Path = BASELINES_DIR / "bilstm",
    seed: int = RANDOM_SEED,
    epochs: int = 18,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    embed_dim: int = 128,
    hidden_dim: int = 128,
    dropout: float = 0.35,
    max_seq_length: int = 128,
    patience: int = 4,
    save_artifacts: bool = True,
) -> Dict[str, object]:
    """Train BiLSTM with early stopping on validation Macro F1 and evaluate on test."""
    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    y_train = np.vstack([encode_defect_labels(v) for v in train_df["defect_labels"]])
    y_val = np.vstack([encode_defect_labels(v) for v in val_df["defect_labels"]])
    y_test = np.vstack([encode_defect_labels(v) for v in test_df["defect_labels"]])

    vocab = WordVocabulary(min_freq=2, max_size=12000).fit(train_df["text"].tolist())
    x_train = vocab.encode_batch(train_df["text"].tolist(), max_len=max_seq_length)
    x_val = vocab.encode_batch(val_df["text"].tolist(), max_len=max_seq_length)
    x_test = vocab.encode_batch(test_df["text"].tolist(), max_len=max_seq_length)

    train_ds = TensorDataset(torch.tensor(x_train, dtype=torch.long), torch.tensor(y_train, dtype=torch.float32))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_classes=len(DEFECT_CATEGORIES),
        num_layers=2,
        dropout=dropout,
    ).to(device)

    pos_weight = _compute_pos_weights(y_train).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    def predict_probs(x_arr: np.ndarray) -> np.ndarray:
        model.eval()
        ds = TensorDataset(torch.tensor(x_arr, dtype=torch.long))
        loader = DataLoader(ds, batch_size=64, shuffle=False)
        chunks = []
        with torch.no_grad():
            for (bx,) in loader:
                logits = model(bx.to(device))
                chunks.append(torch.sigmoid(logits).cpu().numpy())
        return np.vstack(chunks)

    t_start = time.perf_counter()
    epochs_ran = 0
    for epoch in range(1, epochs + 1):
        epochs_ran = epoch
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        val_probs_ep = predict_probs(x_val)
        val_m = compute_multilabel_metrics(y_val, val_probs_ep, thresholds=[0.5] * len(DEFECT_CATEGORIES))
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = float(val_m["macro_f1"])
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    train_duration = float(time.perf_counter() - t_start)
    model.load_state_dict(best_state)

    val_probs = predict_probs(x_val)
    thresholds = optimize_thresholds(y_val, val_probs)
    val_metrics = compute_multilabel_metrics(y_val, val_probs, thresholds=thresholds)

    t_inf = time.perf_counter()
    test_probs = predict_probs(x_test)
    infer_total_sec = float(time.perf_counter() - t_inf)
    infer_ms = (infer_total_sec * 1000.0) / max(len(test_df), 1)

    test_metrics = compute_multilabel_metrics(y_test, test_probs, thresholds=thresholds)
    pr_curves = compute_pr_curves(y_test, test_probs)

    cfg = {
        "embed_dim": embed_dim,
        "hidden_dim": hidden_dim,
        "num_layers": 2,
        "dropout": dropout,
        "max_seq_length": max_seq_length,
        "learning_rate": lr,
        "batch_size": batch_size,
        "epochs_configured": epochs,
        "epochs_ran": epochs_ran,
        "seed": seed,
        "device": str(device),
    }

    size_mb = 0.0
    if save_artifacts:
        save_bilstm_bundle(output_dir, model, vocab, cfg, thresholds)
        size_mb = measure_model_size_mb(output_dir)

    return {
        "model_key": "bilstm",
        "display_name": "BiLSTM",
        "seed": seed,
        "config": cfg,
        "train_duration_sec": round(train_duration, 3),
        "inference_total_sec": round(infer_total_sec, 4),
        "inference_ms_per_sample": round(infer_ms, 4),
        "model_size_mb": size_mb,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "pr_curves": pr_curves,
        "test_probs": test_probs,
    }
