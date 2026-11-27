"""Automated tests for PDF, DOCX, TXT, and CSV document extraction."""

import io

import pymupdf
import pytest
from docx import Document

from src.document_processing.extractor import extract_document_text


def test_txt_extraction() -> None:
    txt = b"Section 1: Steel plate has visible scratches.\n\nSection 2: Oven passed inspection with zero defects."
    doc = extract_document_text(txt, filename="report.txt")
    assert doc.file_type == "TXT"
    assert len(doc.sections) == 2


def test_csv_extraction() -> None:
    csv_bytes = (
        b"lot_id,inspection_notes\n"
        b"L1,Aluminum sheet contains multiple scratches on top surface.\n"
        b"L2,Batch passed dimensional verification with no defects.\n"
    )
    doc = extract_document_text(csv_bytes, filename="logs.csv")
    assert doc.file_type == "CSV"
    assert len(doc.sections) == 2
    assert "scratches" in doc.sections[0].lower()


def test_docx_extraction() -> None:
    buf = io.BytesIO()
    d = Document()
    d.add_paragraph("Hydraulic press seal is leaking oil during clamping.")
    d.add_paragraph("Current coolant line passed pressure check.")
    d.save(buf)
    doc = extract_document_text(buf.getvalue(), filename="maintenance.docx")
    assert doc.file_type == "DOCX"
    assert len(doc.sections) == 2
    assert "leaking" in doc.raw_text.lower()


def test_pdf_extraction() -> None:
    pdf_doc = pymupdf.open()
    page = pdf_doc.new_page()
    page.insert_text((72, 72), "Raw material resin contains excessive moisture and foreign particles.")
    pdf_bytes = pdf_doc.tobytes()
    pdf_doc.close()

    res = extract_document_text(pdf_bytes, filename="material_report.pdf", enable_ocr=False)
    assert res.file_type == "PDF"
    assert len(res.sections) >= 1
    assert "moisture" in res.raw_text.lower()


def test_empty_and_unsupported_documents() -> None:
    with pytest.raises(ValueError):
        extract_document_text(b"", filename="empty.txt")
    with pytest.raises(ValueError):
        extract_document_text(b"   \n  ", filename="blank.txt")
    with pytest.raises(ValueError):
        extract_document_text(b"binary", filename="image.png")


def test_malformed_documents() -> None:
    with pytest.raises(Exception):
        extract_document_text(b"not-a-valid-pdf-header", filename="broken.pdf", enable_ocr=False)
    with pytest.raises(Exception):
        extract_document_text(b"not-a-valid-docx-zip", filename="broken.docx")
    with pytest.raises(ValueError):
        extract_document_text(b"col1,col2\n,\n", filename="empty_rows.csv")
