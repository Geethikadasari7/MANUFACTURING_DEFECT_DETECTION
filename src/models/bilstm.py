"""Model C: PyTorch Bidirectional LSTM baseline for multi-label defect classification.

Independently developed and maintained for Deep Learning-Based Defect Detection in Manufacturing.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from src.config import DEFECT_CATEGORIES
from src.preprocessing.text_cleaner import tokenize_words

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


class WordVocabulary:
    """Word vocabulary mapping tokens to integer IDs."""

    def __init__(self, min_freq: int = 2, max_size: int = 12000) -> None:
        self.min_freq = min_freq
        self.max_size = max_size
        self.token_to_idx: Dict[str, int] = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        self.idx_to_token: List[str] = [PAD_TOKEN, UNK_TOKEN]

    def fit(self, texts: Sequence[str]) -> "WordVocabulary":
        counts: Counter[str] = Counter()
        for t in texts:
            counts.update(tokenize_words(t))
        for tok, freq in counts.most_common(self.max_size - 2):
            if freq < self.min_freq:
                break
            if tok not in self.token_to_idx:
                self.token_to_idx[tok] = len(self.idx_to_token)
                self.idx_to_token.append(tok)
        return self

    def encode(self, text: str, max_len: int = 128) -> List[int]:
        tokens = tokenize_words(text)[:max_len]
        unk_id = self.token_to_idx[UNK_TOKEN]
        ids = [self.token_to_idx.get(tok, unk_id) for tok in tokens]
        if len(ids) < max_len:
            ids.extend([0] * (max_len - len(ids)))
        return ids

    def encode_batch(self, texts: Sequence[str], max_len: int = 128) -> np.ndarray:
        return np.asarray([self.encode(t, max_len=max_len) for t in texts], dtype=np.int64)

    def to_dict(self) -> Dict[str, object]:
        return {
            "min_freq": self.min_freq,
            "max_size": self.max_size,
            "idx_to_token": self.idx_to_token,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "WordVocabulary":
        vocab = cls(min_freq=int(payload["min_freq"]), max_size=int(payload["max_size"]))
        vocab.idx_to_token = list(payload["idx_to_token"])
        vocab.token_to_idx = {tok: i for i, tok in enumerate(vocab.idx_to_token)}
        return vocab

    def __len__(self) -> int:
        return len(self.idx_to_token)


class BiLSTMClassifier(nn.Module):
    """Bidirectional LSTM with masked mean+max pooling and multi-label logits."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_classes: int = len(DEFECT_CATEGORIES),
        num_layers: int = 2,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embed_drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = (input_ids != 0).unsqueeze(-1).float()  # (B, L, 1)
        emb = self.embed_drop(self.embedding(input_ids))
        out, _ = self.lstm(emb)  # (B, L, 2*H)

        # Masked mean pooling
        masked_out = out * mask
        lengths = mask.sum(dim=1).clamp(min=1.0)
        mean_pool = masked_out.sum(dim=1) / lengths

        # Masked max pooling
        neg_inf = torch.full_like(out, -1e9)
        max_pool = torch.where(mask.bool(), out, neg_inf).max(dim=1).values

        features = torch.cat([mean_pool, max_pool], dim=-1)
        return self.head(features)


def save_bilstm_bundle(
    output_dir: Path,
    model: BiLSTMClassifier,
    vocab: WordVocabulary,
    config: Dict[str, object],
    thresholds: List[float],
) -> Path:
    """Save BiLSTM weights, vocabulary, thresholds, and configuration."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "bilstm_weights.pt")
    with open(out / "bilstm_vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab.to_dict(), f, indent=2)
    with open(out / "bilstm_config.json", "w", encoding="utf-8") as f:
        json.dump({**config, "thresholds": thresholds, "categories": DEFECT_CATEGORIES}, f, indent=2)
    return out


def load_bilstm_bundle(
    model_dir: Path,
    device: Optional[torch.device] = None,
) -> tuple[BiLSTMClassifier, WordVocabulary, Dict[str, object]]:
    """Load saved BiLSTM model, vocabulary, and configuration."""
    d = Path(model_dir)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(d / "bilstm_vocab.json", "r", encoding="utf-8") as f:
        vocab = WordVocabulary.from_dict(json.load(f))
    with open(d / "bilstm_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        embed_dim=int(cfg["embed_dim"]),
        hidden_dim=int(cfg["hidden_dim"]),
        num_classes=len(DEFECT_CATEGORIES),
        num_layers=int(cfg.get("num_layers", 2)),
        dropout=float(cfg["dropout"]),
    )
    state = torch.load(d / "bilstm_weights.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, vocab, cfg
