"""HTML-safe highlighted text renderer for extracted defect evidence spans."""

from __future__ import annotations

import html
import re
from typing import Dict, List

import streamlit as st


def render_highlighted_text(text: str, evidence: List[Dict[str, str]]) -> None:
    """Highlight exact verbatim evidence spans inside the input text safely."""
    escaped = html.escape(text)
    if not evidence:
        st.markdown(
            f"<div style='padding:12px;border-radius:8px;background:#f8fafc;border:1px solid #cbd5e1;color:#0f172a;line-height:1.6'>{escaped}</div>",
            unsafe_allow_html=True,
        )
        return

    highlighted = escaped
    spans = sorted({ev["span"] for ev in evidence if ev.get("span")}, key=len, reverse=True)
    for sp in spans:
        esc_sp = html.escape(sp)
        if len(esc_sp) < 3:
            continue
        pattern = re.compile(re.escape(esc_sp), flags=re.IGNORECASE)
        highlighted = pattern.sub(
            lambda m: f"<mark style='background:#fef08a;color:#7f1d1d;padding:1px 4px;border-radius:4px;font-weight:600'>{m.group(0)}</mark>",
            highlighted,
            count=2,
        )

    st.markdown(
        f"<div style='padding:12px;border-radius:8px;background:#f8fafc;border:1px solid #cbd5e1;color:#0f172a;line-height:1.6'>{highlighted}</div>",
        unsafe_allow_html=True,
    )
