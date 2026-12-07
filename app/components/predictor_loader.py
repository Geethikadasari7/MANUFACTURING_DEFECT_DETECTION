"""Safe model loading helper with user-friendly Streamlit error reporting."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional

import streamlit as st

if TYPE_CHECKING:
    from src.inference.predictor import ManufactureSensePredictor


def load_predictor_safely(
    get_predictor_fn: Callable[[str], ManufactureSensePredictor],
    model_key: str,
) -> Optional[ManufactureSensePredictor]:
    """Load the requested predictor and show an actionable UI alert if artifacts are missing."""
    try:
        return get_predictor_fn(model_key)
    except FileNotFoundError:
        st.error(
            (
                f"Trained checkpoint files for `{model_key}` were not found on disk. "
                "If you just cloned this repository, train the models first with "
                "`python scripts/train_baselines.py`, `python scripts/train_bilstm.py`, "
                "and `python scripts/train_proposed_model.py` (or download trained weights into `models/`)."
            ),
            title="Model checkpoint unavailable",
            icon=":material/error:",
        )
        return None
    except Exception as exc:
        st.error(
            f"Unable to initialize model `{model_key}`: {exc}",
            title="Model loading failed",
            icon=":material/error:",
        )
        return None
