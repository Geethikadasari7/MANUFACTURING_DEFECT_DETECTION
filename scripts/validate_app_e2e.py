"""Phase 7: End-to-end validation of document extraction, inference pipeline, and Streamlit server."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pymupdf
from docx import Document

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.document_processing.extractor import extract_document_text
from src.inference.predictor import ManufactureSensePredictor
from src.reporting.history import append_history_entry, get_dashboard_summary
from src.reporting.report_builder import result_to_csv_bytes, result_to_json_bytes, result_to_markdown


def validate_all_workflows() -> dict:
    predictor = ManufactureSensePredictor(model_key="manufacturesense_dl")

    # 1. Direct text scenarios
    scenarios = {
        "surface_defect": "The steel sheet contains several visible scratches along its surface. The finishing quality is below standard.",
        "material_defect": "The raw material received from the supplier contains excessive moisture and foreign particles, making it unsuitable for production.",
        "process_defect": "The heating temperature reached 280°C, exceeding the specified operating limit of 220°C.",
        "multi_defect_single_line": "LWR BOLT FOR OIL COOLER FLANGE LOOSE, CRACKED AND LEAKING OIL.",
        "normal": "The manufactured components passed dimensional inspection and complied with the required material specifications.",
        "negation": "The product was inspected for cracks and none were found.",
        "historical": "The previous batch had cracks, but the current batch passed inspection.",
        "resolved": "The hydraulic seal leak reported yesterday on Press-04 was repaired and verified leak-free during morning startup checks.",
        "hypothetical": "SOP note: If oven temperature exceeds 230°C, thermal scorching could occur; current run remained stable at 195°C.",
        "unknown": "Batch B-409 placed on hold pending metallurgical lab results; insufficient information to confirm.",
    }
    text_results = {}
    for name, txt in scenarios.items():
        r = predictor.analyze_document(txt)
        text_results[name] = {
            "defect_present": r.defect_present,
            "finding_type": r.finding_type,
            "categories": r.predicted_categories,
            "severity": r.severity,
            "evidence_spans": [e["span"] for e in r.evidence],
            "inference_ms": r.total_inference_ms,
        }

    # 2. Multi-format document uploads (PDF, DOCX, TXT, CSV)
    pdf_doc = pymupdf.open()
    page = pdf_doc.new_page()
    page.insert_text(
        (72, 72),
        "Section 1: Blade wear plates are cracked and worn.\n\n"
        "Section 2: Final dimensional check passed with zero deviations.",
    )
    pdf_bytes = pdf_doc.tobytes()
    pdf_doc.close()

    docx_buf = io.BytesIO()
    d = Document()
    d.add_paragraph("Hydraulic cylinder seal leaking fluid during clamping.")
    d.add_paragraph("Previous batch had minor scratches, current batch passed inspection.")
    d.save(docx_buf)

    txt_bytes = Path("data/samples/sample_inspection_report.txt").read_bytes()
    csv_bytes = Path("data/samples/sample_batch_logs.csv").read_bytes()

    doc_results = {}
    for fname, raw in [
        ("test_report.pdf", pdf_bytes),
        ("test_report.docx", docx_buf.getvalue()),
        ("sample_inspection_report.txt", txt_bytes),
        ("sample_batch_logs.csv", csv_bytes),
    ]:
        extracted = extract_document_text(raw, filename=fname, enable_ocr=False)
        analyzed = predictor.analyze_document(extracted.sections)
        doc_results[fname] = {
            "file_type": extracted.file_type,
            "num_sections": len(extracted.sections),
            "defect_present": analyzed.defect_present,
            "categories": analyzed.predicted_categories,
            "severity": analyzed.severity,
            "evidence_count": len(analyzed.evidence),
            "csv_export_bytes": len(result_to_csv_bytes(analyzed, fname)),
            "md_export_bytes": len(result_to_markdown(analyzed, fname)),
            "json_export_bytes": len(result_to_json_bytes(analyzed, fname)),
        }

    # 3. Verify Streamlit server boots and serves HTTP 200
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run", "app/main.py",
            "--server.headless", "true",
            "--server.port", "8512",
            "--browser.gatherUsageStats", "false",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    streamlit_ok = False
    http_status = None
    try:
        for _ in range(25):
            time.sleep(1)
            try:
                with urllib.request.urlopen("http://127.0.0.1:8512/_stcore/health", timeout=3) as resp:
                    http_status = resp.status
                    if http_status == 200:
                        streamlit_ok = True
                        break
            except Exception:
                continue
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    report = {
        "streamlit_health_ok": streamlit_ok,
        "streamlit_http_status": http_status,
        "text_scenarios": text_results,
        "document_uploads": doc_results,
    }
    Path("reports").mkdir(parents=True, exist_ok=True)
    with open("reports/app_validation_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    assert streamlit_ok, "Streamlit server did not return HTTP 200 health check!"


if __name__ == "__main__":
    validate_all_workflows()
