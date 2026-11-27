"""End-to-end application workflow tests: document upload -> inference -> history -> export."""

import json
from pathlib import Path

import pytest

from src.config import PROPOSED_MODEL_DIR
from src.document_processing.extractor import extract_document_text
from src.inference.predictor import ManufactureSensePredictor
from src.reporting.history import append_history_entry, get_dashboard_summary, load_history
from src.reporting.report_builder import result_to_csv_bytes, result_to_json_bytes, result_to_markdown


def test_end_to_end_history_and_exports(tmp_path: Path) -> None:
    if not (PROPOSED_MODEL_DIR / "manufacturesense_dl" / "model_weights.pt").exists():
        pytest.skip("MANUFACTURING_DEFECT_DETECTION has not been trained yet.")

    predictor = ManufactureSensePredictor(model_key="manufacturesense_dl")
    doc = extract_document_text(
        b"The steel plate shows visible scratches.\n\nFinal dimensional check passed with zero deviations.",
        filename="shift_report.txt",
    )
    res = predictor.analyze_document(doc.sections)
    assert len(res.section_results) == 2

    hist_path = tmp_path / "history.csv"
    append_history_entry(
        result=res,
        source_kind="Document (TXT)",
        source_ref=doc.filename,
        product_name="Steel plate",
        manufacturing_stage="Final QC",
        machine="Roller-01",
        history_path=hist_path,
    )
    hist_df = load_history(hist_path)
    assert len(hist_df) == 1
    summary = get_dashboard_summary(hist_path)
    assert summary["total_reports"] == 1

    md = result_to_markdown(res, source_name=doc.filename)
    assert "MANUFACTURING_DEFECT_DETECTION" in md

    csv_bytes = result_to_csv_bytes(res, source_name=doc.filename)
    assert b"section_index" in csv_bytes

    parsed_json = json.loads(result_to_json_bytes(res, source_name=doc.filename).decode("utf-8"))
    assert parsed_json["source"] == doc.filename
    assert len(parsed_json["sections"]) == 2
