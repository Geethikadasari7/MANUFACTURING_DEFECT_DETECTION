"""Phase 6: Application reliability, edge-case, memory, and checkpoint-failure tests."""

from __future__ import annotations

import io
import os
from pathlib import Path

import psutil
import pymupdf
import pytest
from docx import Document

from src.config import PROPOSED_MODEL_DIR
from src.document_processing.extractor import extract_document_text
from src.inference.predictor import ManufactureSensePredictor


@pytest.fixture(scope="module")
def dl_predictor() -> ManufactureSensePredictor:
    if not (PROPOSED_MODEL_DIR / "manufacturesense_dl" / "model_weights.pt").exists():
        pytest.skip("MANUFACTURING_DEFECT_DETECTION checkpoint not available.")
    return ManufactureSensePredictor(model_key="manufacturesense_dl", device="cpu")


def test_large_multipage_pdf_and_deduplication(dl_predictor: ManufactureSensePredictor) -> None:
    pdf_doc = pymupdf.open()
    for page_num in range(10):
        page = pdf_doc.new_page()
        page.insert_text(
            (72, 72),
            f"Page {page_num + 1} Inspection Log.\n\n"
            "The rolled steel plate contains several visible surface scratches.\n\n"
            "All dimensional gauges remained within tolerance.",
        )
    raw = pdf_doc.tobytes()
    pdf_doc.close()

    doc = extract_document_text(raw, filename="large_10page_report.pdf", enable_ocr=False)
    assert len(doc.sections) >= 10

    res = dl_predictor.analyze_document(doc.sections)
    assert res.defect_present == "Yes"
    # Repeated identical defect across 10 pages should be deduplicated in aggregated categories
    assert res.predicted_categories.count("Surface Defects") == 1


def test_docx_table_material_specifications(dl_predictor: ManufactureSensePredictor) -> None:
    buf = io.BytesIO()
    d = Document()
    d.add_paragraph("Incoming Material Inspection Certificate")
    table = d.add_table(rows=2, cols=3)
    table.cell(0, 0).text = "Parameter"
    table.cell(0, 1).text = "Measured"
    table.cell(0, 2).text = "Result"
    table.cell(1, 0).text = "Resin Moisture & Foreign Particles"
    table.cell(1, 1).text = "0.42% moisture (limit 0.10%) with foreign particles"
    table.cell(1, 2).text = "Contains excessive moisture and foreign particles; unsuitable for molding"
    d.save(buf)

    doc = extract_document_text(buf.getvalue(), filename="material_spec_table.docx")
    assert any("0.42%" in s for s in doc.sections)
    res = dl_predictor.analyze_document(doc.sections)
    assert res.defect_present == "Yes"
    assert "Material Defects" in res.predicted_categories


def test_units_tolerances_and_contradictory_statements(dl_predictor: ManufactureSensePredictor) -> None:
    # Units & tolerances in process and dimensional reports
    res_units = dl_predictor.analyze_document(
        "Curing oven temperature reached 280°C, exceeding the specified 220°C limit. "
        "Plate thickness measured 5.45 mm against 5.00 +/- 0.05 mm tolerance."
    )
    assert res_units.defect_present == "Yes"
    assert len(res_units.predicted_categories) >= 1

    # Contrastive statement where defect IS present in second clause despite positive first clause
    res_contra = dl_predictor.analyze_section(
        "Motor housing passed visual checks, but the shaft bearing is overheating and leaking oil."
    )
    assert res_contra.defect_present == "Yes"
    assert "Machine and Equipment Failures" in res_contra.predicted_categories

    # Historical vs active resolved check
    res_hist = dl_predictor.analyze_section(
        "The previous batch exhibited surface cracks, but the current batch passed inspection."
    )
    assert res_hist.defect_present == "No"


def test_missing_checkpoint_raises_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.inference.predictor as pred_mod

    monkeypatch.setattr(pred_mod, "PROPOSED_MODEL_DIR", tmp_path / "nonexistent_proposed")
    with pytest.raises(Exception):
        ManufactureSensePredictor(model_key="manufacturesense_dl")


def test_cpu_inference_memory_and_latency(dl_predictor: ManufactureSensePredictor) -> None:
    proc = psutil.Process(os.getpid())
    rss_before_mb = proc.memory_info().rss / (1024 * 1024)
    res = dl_predictor.analyze_section(
        "Hydraulic cylinder seal leaking oil near the main press actuator."
    )
    rss_after_mb = proc.memory_info().rss / (1024 * 1024)
    assert res.total_inference_ms < 2000.0 if hasattr(res, "total_inference_ms") else res.inference_ms < 2000.0
    assert rss_after_mb < 3500.0  # Comfortable on a standard laptop (< 3.5 GB RSS)
    assert rss_before_mb > 0
