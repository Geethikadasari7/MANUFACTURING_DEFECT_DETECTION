"""Extract structured text and sections from PDF, DOCX, TXT, and CSV files."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, List, Optional, Union

import pymupdf
import pandas as pd
from docx import Document

from src.preprocessing.text_cleaner import split_document_sections

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".csv"}


@dataclass
class DocumentExtractionResult:
    """Extracted document content and metadata."""

    filename: str
    file_type: str
    raw_text: str
    sections: List[str] = field(default_factory=list)
    used_ocr: bool = False
    warnings: List[str] = field(default_factory=list)


def _extract_pdf(raw_bytes: bytes, enable_ocr: bool = True) -> tuple[str, bool, List[str]]:
    warnings: List[str] = []
    used_ocr = False
    pages_text: List[str] = []

    with pymupdf.open(stream=raw_bytes, filetype="pdf") as doc:
        for page_idx, page in enumerate(doc):
            txt = page.get_text("text").strip()
            if not txt and enable_ocr:
                try:
                    import pytesseract
                    from PIL import Image

                    pix = page.get_pixmap(dpi=200)
                    img = Image.open(io.BytesIO(pix.tobytes("png")))
                    ocr_txt = pytesseract.image_to_string(img).strip()
                    if ocr_txt:
                        txt = ocr_txt
                        used_ocr = True
                except Exception as exc:
                    warnings.append(
                        f"Page {page_idx + 1} has no embedded text; OCR unavailable ({exc})."
                    )
            if txt:
                pages_text.append(txt)

    return "\n\n".join(pages_text).strip(), used_ocr, warnings


def _extract_docx(raw_bytes: bytes) -> str:
    doc = Document(io.BytesIO(raw_bytes))
    chunks: List[str] = []
    for para in doc.paragraphs:
        txt = para.text.strip()
        if txt:
            chunks.append(txt)
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                chunks.append(" | ".join(cells))
    return "\n\n".join(chunks).strip()


def _extract_csv(raw_bytes: bytes) -> tuple[str, List[str]]:
    df = pd.read_csv(io.BytesIO(raw_bytes))
    if df.empty:
        return "", []

    # Identify most informative text columns or combine row fields
    preferred_cols = [
        c for c in df.columns
        if any(k in c.lower() for k in ("text", "report", "desc", "issue", "defect", "note", "problem", "action", "observation"))
    ]
    cols_to_use = preferred_cols if preferred_cols else list(df.columns)

    sections: List[str] = []
    for _, row in df.iterrows():
        parts = []
        for col in cols_to_use:
            val = row.get(col)
            if pd.notna(val) and str(val).strip():
                if len(cols_to_use) == 1:
                    parts.append(str(val).strip())
                else:
                    parts.append(f"{col}: {str(val).strip()}")
        if parts:
            sections.append(" ; ".join(parts))

    return "\n".join(sections), sections


def extract_document_text(
    file_source: Union[str, Path, bytes, BinaryIO],
    filename: Optional[str] = None,
    enable_ocr: bool = True,
    max_section_chars: int = 450,
) -> DocumentExtractionResult:
    """Extract text and logical sections from a PDF, DOCX, TXT, or CSV file."""
    if isinstance(file_source, (str, Path)):
        path = Path(file_source)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        resolved_name = filename or path.name
        raw_bytes = path.read_bytes()
    elif isinstance(file_source, bytes):
        resolved_name = filename or "uploaded_document"
        raw_bytes = file_source
    else:
        resolved_name = filename or getattr(file_source, "name", "uploaded_document")
        raw_bytes = file_source.read()

    ext = Path(resolved_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{ext}'. Supported formats: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if not raw_bytes:
        raise ValueError(f"Uploaded file '{resolved_name}' is empty.")

    warnings: List[str] = []
    used_ocr = False

    if ext == ".pdf":
        raw_text, used_ocr, warnings = _extract_pdf(raw_bytes, enable_ocr=enable_ocr)
        sections = split_document_sections(raw_text, max_chars=max_section_chars)
    elif ext == ".docx":
        raw_text = _extract_docx(raw_bytes)
        sections = split_document_sections(raw_text, max_chars=max_section_chars)
    elif ext == ".txt":
        raw_text = raw_bytes.decode("utf-8", errors="replace").strip()
        sections = split_document_sections(raw_text, max_chars=max_section_chars)
    else:  # .csv
        raw_text, csv_sections = _extract_csv(raw_bytes)
        sections = csv_sections

    if not raw_text.strip() or not sections:
        raise ValueError(f"No readable text content found in '{resolved_name}'.")

    return DocumentExtractionResult(
        filename=resolved_name,
        file_type=ext.lstrip(".").upper(),
        raw_text=raw_text,
        sections=sections,
        used_ocr=used_ocr,
        warnings=warnings,
    )
