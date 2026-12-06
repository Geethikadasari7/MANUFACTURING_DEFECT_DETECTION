"""Model D: Proposed MANUFACTURING_DEFECT_DETECTION (DistilBERT Multi-Task Defect & Severity Model).

Independently developed and maintained for Deep Learning-Based Defect Detection in Manufacturing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer
from transformers.utils import logging as hf_logging

from src.config import DEFAULT_BACKBONE, DEFECT_CATEGORIES, MAX_SEQ_LENGTH, SEVERITY_LABELS


class ManufactureSenseDL(nn.Module):
    """Fine-tuned DistilBERT encoder with multi-label defect head and severity head."""

    def __init__(
        self,
        backbone_name: str = DEFAULT_BACKBONE,
        num_defect_classes: int = len(DEFECT_CATEGORIES),
        num_severity_classes: int = len(SEVERITY_LABELS),
        dropout: float = 0.25,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.num_defect_classes = num_defect_classes
        self.num_severity_classes = num_severity_classes
        self.dropout_rate = dropout

        if pretrained:
            self.encoder_config = AutoConfig.from_pretrained(backbone_name)
            # Suppress expected UNEXPECTED-key report for unused MLM pretraining head (vocab_*)
            prev_verbosity = hf_logging.get_verbosity()
            hf_logging.set_verbosity_error()
            try:
                self.encoder = AutoModel.from_pretrained(backbone_name, config=self.encoder_config)
            finally:
                hf_logging.set_verbosity(prev_verbosity)
        else:
            self.encoder_config = AutoConfig.from_pretrained(backbone_name)
            self.encoder = AutoModel.from_config(self.encoder_config)

        hidden_size = int(self.encoder_config.hidden_size)
        self.dropout = nn.Dropout(dropout)
        # Fuse [CLS] and attention-masked mean pooling for richer sentence representation
        self.proj = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.defect_head = nn.Linear(hidden_size, num_defect_classes)
        self.severity_head = nn.Linear(hidden_size, num_severity_classes)

    def encode_pooled(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq_out = outputs.last_hidden_state  # (B, L, H)
        cls_vec = seq_out[:, 0, :]

        mask = attention_mask.unsqueeze(-1).float()
        summed = (seq_out * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1.0)
        mean_vec = summed / counts

        fused = torch.cat([cls_vec, mean_vec], dim=-1)
        return self.proj(self.dropout(fused))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        rep = self.encode_pooled(input_ids=input_ids, attention_mask=attention_mask)
        defect_logits = self.defect_head(rep)
        severity_logits = self.severity_head(rep)
        return defect_logits, severity_logits


def save_proposed_bundle(
    output_dir: Path,
    model: ManufactureSenseDL,
    tokenizer,
    model_config: Dict[str, object],
    training_config: Dict[str, object],
    thresholds: List[float],
    eval_metadata: Optional[Dict[str, object]] = None,
) -> Path:
    """Save MANUFACTURING_DEFECT_DETECTION weights, tokenizer, configs, and label mappings."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), out / "model_weights.pt")
    tokenizer.save_pretrained(out / "tokenizer")
    model.encoder_config.save_pretrained(out / "encoder_config")

    with open(out / "model_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                **model_config,
                "backbone_name": model.backbone_name,
                "dropout": model.dropout_rate,
                "max_seq_length": int(training_config.get("max_seq_length", MAX_SEQ_LENGTH)),
                "thresholds": thresholds,
            },
            f,
            indent=2,
        )

    with open(out / "label_mappings.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "defect_categories": DEFECT_CATEGORIES,
                "severity_labels": SEVERITY_LABELS,
            },
            f,
            indent=2,
        )

    with open(out / "training_config.json", "w", encoding="utf-8") as f:
        json.dump(training_config, f, indent=2)

    if eval_metadata is not None:
        with open(out / "eval_metadata.json", "w", encoding="utf-8") as f:
            json.dump(eval_metadata, f, indent=2)

    return out


def load_proposed_bundle(
    model_dir: Path,
    device: Optional[torch.device] = None,
) -> Tuple[ManufactureSenseDL, AutoTokenizer, Dict[str, object]]:
    """Load saved MANUFACTURING_DEFECT_DETECTION model, tokenizer, and metadata."""
    d = Path(model_dir)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(d / "model_config.json", "r", encoding="utf-8") as f:
        model_cfg = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(d / "tokenizer")
    encoder_cfg = AutoConfig.from_pretrained(d / "encoder_config")

    model = ManufactureSenseDL.__new__(ManufactureSenseDL)
    nn.Module.__init__(model)
    model.backbone_name = str(model_cfg["backbone_name"])
    model.num_defect_classes = len(DEFECT_CATEGORIES)
    model.num_severity_classes = len(SEVERITY_LABELS)
    model.dropout_rate = float(model_cfg.get("dropout", 0.25))
    model.encoder_config = encoder_cfg
    model.encoder = AutoModel.from_config(encoder_cfg)
    hidden_size = int(encoder_cfg.hidden_size)
    model.dropout = nn.Dropout(model.dropout_rate)
    model.proj = nn.Sequential(
        nn.Linear(hidden_size * 2, hidden_size),
        nn.GELU(),
        nn.Dropout(model.dropout_rate),
    )
    model.defect_head = nn.Linear(hidden_size, model.num_defect_classes)
    model.severity_head = nn.Linear(hidden_size, model.num_severity_classes)

    state = torch.load(d / "model_weights.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, tokenizer, model_cfg
