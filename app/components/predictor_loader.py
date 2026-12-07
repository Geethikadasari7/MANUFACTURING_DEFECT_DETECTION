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
                "Click below to download the pre-trained models from GitHub Release `v1.0.0`, "
                "or run `python scripts/download_models.py`."
            ),
            title="Model checkpoint unavailable",
            icon=":material/error:",
        )
        if st.button("Download Pre-Trained Models (v1.0.0)", key=f"dl_models_{model_key}"):
            from src.models.downloader import ensure_models_downloaded

            with st.spinner("Downloading pre-trained models from GitHub Release (~241 MB)..."):
                try:
                    ensure_models_downloaded()
                    st.rerun()
                except Exception as dl_exc:
                    st.error(f"Model download failed: {dl_exc}", title="Download failed", icon=":material/error:")
        return None
    except Exception as exc:
        st.error(
            f"Unable to initialize model `{model_key}`: {exc}",
            title="Model loading failed",
            icon=":material/error:",
        )
        return None
