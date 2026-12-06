"""Page 6: Proposed Architecture, Dataset Summary, Configuration & Limitations."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.config import PROCESSED_DATA_DIR, PROPOSED_MODEL_DIR


def render_model_information() -> None:
    st.header("Model Architecture & Technical Information")

    model_dir = PROPOSED_MODEL_DIR / "manufacturesense_dl"
    model_cfg = {}
    train_cfg = {}
    eval_meta = {}

    if (model_dir / "model_config.json").exists():
        model_cfg = json.loads((model_dir / "model_config.json").read_text(encoding="utf-8"))
    if (model_dir / "training_config.json").exists():
        train_cfg = json.loads((model_dir / "training_config.json").read_text(encoding="utf-8"))
    if (model_dir / "eval_metadata.json").exists():
        eval_meta = json.loads((model_dir / "eval_metadata.json").read_text(encoding="utf-8"))

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Proposed Architecture: MANUFACTURING_DEFECT_DETECTION")
        seq_len = model_cfg.get("max_seq_length", 128) if model_cfg else 128
        st.markdown(
            f"""
            1. **Tokenizer**: DistilBERT WordPiece tokenizer (`max_seq_length = {seq_len}`).
            2. **Backbone Encoder**: Pretrained `distilbert-base-uncased` (6 transformer layers, 768 hidden dim).
            3. **Contextual Fusion Layer**: Concatenates `[CLS]` token representation and attention-masked mean pooling (`1536 -> 768`, GELU + Dropout `0.25`).
            4. **Multi-Label Defect Head**: Linear projection (`768 -> 6`) trained with class-weighted `BCEWithLogitsLoss`.
            5. **Severity Classification Head**: Linear projection (`768 -> 3` for `Low`, `Medium`, `High`) trained via `CrossEntropyLoss(ignore_index=-100)` using only reliable defective samples.
            6. **Inference Post-Processing**: Validation-tuned per-class thresholds, contextual status/uncertainty check, and verbatim span extraction.
            """
        )
        if model_cfg:
            st.markdown(f"**Model Version:** `{model_cfg.get('version', '1.0.0')}`")

    with c2:
        st.subheader("Training Configuration")
        if train_cfg:
            cfg_df = pd.DataFrame([{"Parameter": k, "Value": str(v)} for k, v in train_cfg.items()])
            st.dataframe(cfg_df, width="stretch", hide_index=True)
        else:
            st.info("Train the proposed model to view saved configuration metadata.")

    st.divider()
    ds_summary_path = PROCESSED_DATA_DIR / "dataset_summary.json"
    if ds_summary_path.exists():
        st.subheader("Dataset Summary & Sources")
        ds = json.loads(ds_summary_path.read_text(encoding="utf-8"))
        full = ds["full_audit"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Samples", full["total_samples"])
        m2.metric("Multi-Label Samples", full["multi_label_count"])
        m3.metric("Train / Val / Test", f"{ds['train_audit']['total_samples']} / {ds['val_audit']['total_samples']} / {ds['test_audit']['total_samples']}")

        src_df = pd.DataFrame([{"Source": k, "Samples": v} for k, v in full["source_counts"].items()])
        st.dataframe(src_df, width="stretch", hide_index=True)

    st.divider()
    st.subheader("Known Limitations")
    st.markdown(
        """
        - **Domain Shift**: Public industrial text corpora (MaintIE, MaintNet, OpenFDA) emphasize mechanical maintenance and medical-device quality recalls; specialized semiconductor or chemical plants should fine-tune on plant-specific NCR logs.
        - **OCR Dependency**: Scanned image-only PDFs require a system installation of Tesseract OCR (`tesseract` binary in PATH); digital PDFs, DOCX, TXT, and CSV work without external binaries.
        - **Severity Granularity**: Severity labels are learned from multi-task supervision and validated rules rather than quantitative engineering tolerance tables (e.g., ASME GD&T).
        - **Human-in-the-Loop**: `Uncertain` predictions and safety-critical High-severity flags require sign-off by a qualified quality engineer.
        """
    )
