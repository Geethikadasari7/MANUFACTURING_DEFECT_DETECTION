"""Exportable report builders (CSV, JSON, Markdown) for analyzed texts and documents."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Dict, List

import pandas as pd

if TYPE_CHECKING:
    from src.inference.predictor import DocumentAnalysisResult


def result_to_markdown(result: DocumentAnalysisResult, source_name: str = "Direct Input") -> str:
    """Format a DocumentAnalysisResult as a readable Markdown quality inspection report."""
    lines: List[str] = [
        "# MANUFACTURING_DEFECT_DETECTION — Inspection Analysis Report",
        "",
        f"- **Source:** {source_name}",
        f"- **Model:** {result.model_name}",
        f"- **Defect Present:** {result.defect_present}",
        f"- **Finding Type:** {result.finding_type}",
        f"- **Predicted Categories:** {', '.join(result.predicted_categories) if result.predicted_categories else 'Normal / None'}",
        f"- **Severity:** {result.severity}",
        f"- **Total Inference Time:** {result.total_inference_ms:.2f} ms",
        "",
        "## Explanation",
        result.explanation,
        "",
        "## Supporting Evidence",
    ]
    if result.evidence:
        for ev in result.evidence:
            sec = f"[{ev['section']}] " if ev.get("section") else ""
            lines.append(f"- {sec}**{ev['category']}** ({ev.get('match_type', 'Explicit')}): `\"{ev['span']}\"`")
    else:
        lines.append("- No defect evidence spans extracted.")

    lines.extend(["", "## Section-Level Breakdown"])
    for sec in result.section_results:
        cats = ", ".join(sec.predicted_categories) if sec.predicted_categories else "Normal / None"
        lines.append(
            f"- **Section {sec.section_index + 1}** | Defect: {sec.defect_present} | Categories: {cats} | Severity: {sec.severity}\n  > {sec.text}"
        )
    return "\n".join(lines)


def result_to_json_bytes(result: DocumentAnalysisResult, source_name: str = "Direct Input") -> bytes:
    """Serialize a DocumentAnalysisResult to UTF-8 JSON bytes."""
    payload: Dict[str, object] = {
        "source": source_name,
        "model_name": result.model_name,
        "defect_present": result.defect_present,
        "finding_type": result.finding_type,
        "predicted_categories": result.predicted_categories,
        "category_probabilities": result.category_probabilities,
        "severity": result.severity,
        "evidence": result.evidence,
        "explanation": result.explanation,
        "total_inference_ms": result.total_inference_ms,
        "sections": [
            {
                "section_index": s.section_index,
                "text": s.text,
                "defect_present": s.defect_present,
                "finding_type": s.finding_type,
                "predicted_categories": s.predicted_categories,
                "category_probabilities": s.category_probabilities,
                "severity": s.severity,
                "evidence": s.evidence,
                "explanation": s.explanation,
                "inference_ms": s.inference_ms,
            }
            for s in result.section_results
        ],
    }
    return json.dumps(payload, indent=2).encode("utf-8")


def result_to_csv_bytes(result: DocumentAnalysisResult, source_name: str = "Direct Input") -> bytes:
    """Serialize section-level inspection findings to UTF-8 CSV bytes."""
    rows = []
    for sec in result.section_results:
        rows.append(
            {
                "source": source_name,
                "section_index": sec.section_index + 1,
                "text": sec.text,
                "defect_present": sec.defect_present,
                "finding_type": sec.finding_type,
                "predicted_categories": "; ".join(sec.predicted_categories) if sec.predicted_categories else "Normal / None",
                "severity": sec.severity,
                "evidence": " | ".join(f"{e['category']}: {e['span']}" for e in sec.evidence),
                "explanation": sec.explanation,
                "inference_ms": sec.inference_ms,
            }
        )
    df = pd.DataFrame(rows)
    return df.to_csv(index=False).encode("utf-8")
