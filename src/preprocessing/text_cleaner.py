"""Text cleaning, negation-preserving normalization, and section chunking."""

from __future__ import annotations

import re
from typing import List

NEGATION_SAFE_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "by", "for", "with", "to", "from", "as",
    "it", "its", "this", "that", "these", "those", "and", "or", "but",
    "if", "into", "onto", "upon", "about", "during", "after", "before",
}


def clean_raw_text(text: str) -> str:
    """Clean placeholder artifacts and normalize whitespace without altering meaning."""
    if not isinstance(text, str):
        return ""
    cleaned = text
    # Normalize MaintIE placeholder tags into readable tokens so models see natural context
    cleaned = re.sub(r"<\s*id\s*>", "unit", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<\s*num\s*>", "N", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<\s*date\s*>", "date", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<\s*sensitive\s*>", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def normalize_for_traditional_ml(text: str, remove_stopwords: bool = False) -> str:
    """Normalize text for TF-IDF / BiLSTM while preserving negation and measurement tokens."""
    cleaned = clean_raw_text(text).lower()
    # Keep alphanumeric, decimal points, degree/percent symbols, and hyphens
    cleaned = re.sub(r"[^a-z0-9.%°/-]+", " ", cleaned)
    tokens = cleaned.split()
    if remove_stopwords:
        tokens = [t for t in tokens if t not in NEGATION_SAFE_STOPWORDS]
    return " ".join(tokens)


def tokenize_words(text: str) -> List[str]:
    """Tokenize cleaned text into word tokens for BiLSTM vocabulary and matching."""
    norm = normalize_for_traditional_ml(text, remove_stopwords=False)
    return re.findall(r"[a-z0-9]+(?:[./-][a-z0-9]+)*", norm)


def split_document_sections(text: str, max_chars: int = 450) -> List[str]:
    """Split a multi-line or multi-sentence manufacturing document into coherent sections.

    Preserves paragraph boundaries first, then splits long paragraphs by sentences
    while keeping sections concise enough for transformer inference without losing context.
    """
    if not isinstance(text, str) or not text.strip():
        return []

    raw_paragraphs = [p.strip() for p in re.split(r"\n\s*\n+|\r\n\r\n+", text) if p.strip()]
    if len(raw_paragraphs) == 1:
        # Also split on single newlines if structured like log lines or bullet points
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if len(lines) > 1:
            raw_paragraphs = lines

    sections: List[str] = []
    for para in raw_paragraphs:
        para = re.sub(r"\s+", " ", para).strip()
        if len(para) <= max_chars:
            sections.append(para)
            continue

        sentences = re.split(r"(?<=[.!?])\s+", para)
        buffer = ""
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if not buffer:
                buffer = sent
            elif len(buffer) + 1 + len(sent) <= max_chars:
                buffer = f"{buffer} {sent}"
            else:
                sections.append(buffer)
                buffer = sent
        if buffer:
            sections.append(buffer)

    return sections


CLAUSE_PROTECTED_MARKERS = (
    "no ", "not ", "none", "never", "without", "zero ", "neither", "nor",
    "but ", "however", "whereas", "although", "except", "previous", "prior",
    "last week", "last month", "resolved", "repaired", "reworked", "if ", "would ",
)


def split_compound_clauses(text: str) -> List[str]:
    """Split a non-negated compound sentence into defect-bearing clauses for multi-label inference.

    Sentences containing negation, contrast, historical, or hypothetical markers are returned
    unsplit so context dependencies (e.g., 'inspected for cracks and none were found') remain intact.
    """
    if not isinstance(text, str) or not text.strip():
        return []
    cleaned = re.sub(r"\s+", " ", text).strip()
    lower = cleaned.lower()
    if any(m in lower for m in CLAUSE_PROTECTED_MARKERS):
        return [cleaned]

    # Split on sentence boundaries, semicolons, or coordinating ', and ' / ' and ' between substantial clauses
    parts = re.split(r"(?<=[.!?;])\s+|,\s+and\s+|\s+and\s+|,\s+", cleaned)
    clauses = [p.strip(" ,;.") for p in parts if len(p.strip(" ,;.").split()) >= 3]
    if len(clauses) <= 1:
        return [cleaned]
    return clauses
