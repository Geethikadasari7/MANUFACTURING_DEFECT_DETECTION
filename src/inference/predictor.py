"""Unified inference pipeline for MANUFACTURING_DEFECT_DETECTION and comparison baselines."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from src.config import (
    BASELINES_DIR,
    DEFECT_CATEGORIES,
    MAX_SEQ_LENGTH,
    PROPOSED_MODEL_DIR,
    SEVERITY_LABELS,
)
from src.inference.evidence_extractor import (
    assess_context_status,
    build_deterministic_explanation,
    extract_evidence_spans,
)
from src.models.baselines import TfidfBaselineModel
from src.models.bilstm import load_bilstm_bundle
from src.models.manufacturesense_dl import load_proposed_bundle
from src.preprocessing.text_cleaner import clean_raw_text, split_compound_clauses, split_document_sections

HIGH_SEVERITY_CUES = (
    "critical", "safety", "fail", "failed", "failure", "unserviceable", "exceeding",
    "exceeds", "contamination", "foreign particles", "excessive moisture", "unsuitable",
    "overheating", "shutdown", "break off", "fracture", "rupture", "sterility", "rejected",
)
LOW_SEVERITY_CUES = (
    "minor", "cosmetic", "slight", "negligible", "superficial", "small scratch", "light wear",
)


@dataclass
class SectionPrediction:
    """Prediction result for a single text report or document section."""

    section_index: int
    text: str
    defect_present: str
    finding_type: str
    predicted_categories: List[str]
    category_probabilities: Dict[str, float]
    severity: str
    severity_probabilities: Dict[str, float]
    evidence: List[Dict[str, str]]
    explanation: str
    inference_ms: float


@dataclass
class DocumentAnalysisResult:
    """Aggregated prediction across all sections of an input text or document."""

    model_name: str
    defect_present: str
    finding_type: str
    predicted_categories: List[str]
    category_probabilities: Dict[str, float]
    severity: str
    evidence: List[Dict[str, str]]
    explanation: str
    section_results: List[SectionPrediction] = field(default_factory=list)
    total_inference_ms: float = 0.0


def _rule_calibrated_severity(
    text: str,
    defect_present: str,
    predicted_categories: Sequence[str],
    model_sev_probs: Optional[Dict[str, float]] = None,
) -> str:
    """Determine final severity from trained severity head + validated safety/spec rules."""
    if defect_present != "Yes" or not predicted_categories:
        return "Unknown"

    lower = text.lower()
    if model_sev_probs:
        # Use trained head prediction unless an explicit safety/spec override applies
        top_sev = max(model_sev_probs.items(), key=lambda kv: kv[1])[0]
        if any(cue in lower for cue in HIGH_SEVERITY_CUES) and model_sev_probs.get("High", 0.0) >= 0.25:
            return "High"
        return top_sev

    if any(cue in lower for cue in HIGH_SEVERITY_CUES):
        return "High"
    if any(cue in lower for cue in LOW_SEVERITY_CUES):
        return "Low"
    if len(predicted_categories) >= 2:
        return "High"
    return "Medium"


class ManufactureSensePredictor:
    """Loads any trained project model and runs single-text or multi-section inference."""

    def __init__(self, model_key: str = "manufacturesense_dl", device: Optional[str] = None) -> None:
        self.model_key = model_key
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.thresholds: Dict[str, float] = {cat: 0.5 for cat in DEFECT_CATEGORIES}
        self._load_model()

    def _load_model(self) -> None:
        if self.model_key == "manufacturesense_dl":
            model_dir = PROPOSED_MODEL_DIR / "manufacturesense_dl"
            self.model, self.tokenizer, cfg = load_proposed_bundle(model_dir, device=self.device)
            self.max_seq_len = int(cfg.get("max_seq_length", MAX_SEQ_LENGTH))
            thr_list = cfg.get("thresholds", [0.5] * len(DEFECT_CATEGORIES))
            self.thresholds = {c: float(t) for c, t in zip(DEFECT_CATEGORIES, thr_list)}
            self.display_name = "MANUFACTURING_DEFECT_DETECTION (DistilBERT)"
        elif self.model_key == "bilstm":
            model_dir = BASELINES_DIR / "bilstm"
            self.model, self.vocab, cfg = load_bilstm_bundle(model_dir, device=self.device)
            self.max_seq_len = int(cfg.get("max_seq_length", 128))
            thr_list = cfg.get("thresholds", [0.5] * len(DEFECT_CATEGORIES))
            self.thresholds = {c: float(t) for c, t in zip(DEFECT_CATEGORIES, thr_list)}
            self.display_name = "BiLSTM Baseline"
        elif self.model_key in {"logistic_regression", "linear_svm"}:
            artifact = BASELINES_DIR / f"{self.model_key}.joblib"
            self.model = TfidfBaselineModel.load(artifact)
            self.thresholds = {c: float(t) for c, t in zip(DEFECT_CATEGORIES, self.model.thresholds)}
            self.display_name = (
                "TF-IDF + Logistic Regression"
                if self.model_key == "logistic_regression"
                else "TF-IDF + Linear SVM"
            )
        else:
            raise ValueError(f"Unknown model_key: {self.model_key}")

    def predict_proba_batch(self, texts: Sequence[str]) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Run raw batch inference, returning (defect_probs, severity_probs_or_None)."""
        cleaned = [clean_raw_text(t) for t in texts]
        if self.model_key in {"logistic_regression", "linear_svm"}:
            return self.model.predict_proba(cleaned), None

        if self.model_key == "bilstm":
            ids = torch.tensor(self.vocab.encode_batch(cleaned, max_len=self.max_seq_len), dtype=torch.long)
            with torch.no_grad():
                logits = self.model(ids.to(self.device))
                probs = torch.sigmoid(logits).cpu().numpy()
            return probs, None

        # MANUFACTURING_DEFECT_DETECTION (DistilBERT)
        enc = self.tokenizer(
            cleaned,
            padding=True,
            truncation=True,
            max_length=self.max_seq_len,
            return_tensors="pt",
        )
        with torch.no_grad():
            def_logits, sev_logits = self.model(
                enc["input_ids"].to(self.device),
                enc["attention_mask"].to(self.device),
            )
            def_probs = torch.sigmoid(def_logits).cpu().numpy()
            sev_probs = torch.softmax(sev_logits, dim=-1).cpu().numpy()
        return def_probs, sev_probs

    def analyze_section(
        self,
        text: str,
        section_index: int = 0,
        clause_aware: bool = True,
    ) -> SectionPrediction:
        """Analyze one report or section and return structured predictions with evidence."""
        t0 = time.perf_counter()
        clauses = split_compound_clauses(text) if clause_aware else [text]
        inputs = [text] + clauses if len(clauses) > 1 else [text]
        def_probs_arr, sev_probs_arr = self.predict_proba_batch(inputs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        agg_def_probs = np.max(def_probs_arr, axis=0)
        cat_probs = {
            cat: float(round(float(p), 4)) for cat, p in zip(DEFECT_CATEGORIES, agg_def_probs)
        }
        predicted = [cat for cat in DEFECT_CATEGORIES if cat_probs[cat] >= self.thresholds[cat]]

        defect_present, finding_type = assess_context_status(
            text=text,
            category_probs=cat_probs,
            predicted_categories=predicted,
            thresholds=self.thresholds,
        )
        if defect_present != "Yes":
            predicted = []

        sev_prob_dict: Dict[str, float] = {}
        if sev_probs_arr is not None:
            # Use full-section severity logits (index 0) to keep severity grounded in full context
            sev_prob_dict = {
                lbl: float(round(float(p), 4)) for lbl, p in zip(SEVERITY_LABELS, sev_probs_arr[0])
            }
        severity = _rule_calibrated_severity(
            text=text,
            defect_present=defect_present,
            predicted_categories=predicted,
            model_sev_probs=sev_prob_dict if sev_prob_dict else None,
        )
        evidence = extract_evidence_spans(text, predicted)
        explanation = build_deterministic_explanation(
            defect_present=defect_present,
            finding_type=finding_type,
            predicted_categories=predicted,
            severity=severity,
            evidence=evidence,
        )

        return SectionPrediction(
            section_index=section_index,
            text=text,
            defect_present=defect_present,
            finding_type=finding_type,
            predicted_categories=predicted,
            category_probabilities=cat_probs,
            severity=severity,
            severity_probabilities=sev_prob_dict,
            evidence=evidence,
            explanation=explanation,
            inference_ms=round(elapsed_ms, 2),
        )

    def analyze_document(self, text_or_sections: str | Sequence[str]) -> DocumentAnalysisResult:
        """Analyze a full text or pre-split sections, deduplicating repeated defect findings."""
        if isinstance(text_or_sections, str):
            sections = split_document_sections(text_or_sections)
            if not sections and text_or_sections.strip():
                sections = [text_or_sections.strip()]
        else:
            sections = [s.strip() for s in text_or_sections if str(s).strip()]

        if not sections:
            return DocumentAnalysisResult(
                model_name=self.display_name,
                defect_present="Uncertain",
                finding_type="Insufficient Information",
                predicted_categories=[],
                category_probabilities={c: 0.0 for c in DEFECT_CATEGORIES},
                severity="Unknown",
                evidence=[],
                explanation="No readable content was provided for analysis.",
                section_results=[],
                total_inference_ms=0.0,
            )

        section_results = [self.analyze_section(sec, idx) for idx, sec in enumerate(sections)]
        total_ms = round(sum(r.inference_ms for r in section_results), 2)

        # Aggregate max probabilities per category across sections
        agg_probs = {
            cat: max(r.category_probabilities[cat] for r in section_results)
            for cat in DEFECT_CATEGORIES
        }

        # Deduplicate categories and evidence spans across sections
        agg_cats: List[str] = []
        for r in section_results:
            for cat in r.predicted_categories:
                if cat not in agg_cats:
                    agg_cats.append(cat)

        agg_evidence: List[Dict[str, str]] = []
        seen_ev: set[tuple[str, str]] = set()
        for r in section_results:
            for ev in r.evidence:
                key = (ev["category"], ev["span"].lower())
                if key not in seen_ev:
                    seen_ev.add(key)
                    agg_evidence.append({**ev, "section": f"Section {r.section_index + 1}"})

        if agg_cats:
            defect_present = "Yes"
            finding_type = "Explicitly Stated Defect"
        elif any(r.defect_present == "Uncertain" for r in section_results):
            defect_present = "Uncertain"
            finding_type = "Uncertain Finding"
        else:
            defect_present = "No"
            finding_type = section_results[0].finding_type

        sev_order = {"High": 3, "Medium": 2, "Low": 1, "Unknown": 0}
        if defect_present == "Yes":
            agg_sev = max((r.severity for r in section_results if r.defect_present == "Yes"), key=lambda s: sev_order.get(s, 0), default="Medium")
        else:
            agg_sev = "Unknown"

        explanation = build_deterministic_explanation(
            defect_present=defect_present,
            finding_type=finding_type,
            predicted_categories=agg_cats,
            severity=agg_sev,
            evidence=agg_evidence,
        )

        return DocumentAnalysisResult(
            model_name=self.display_name,
            defect_present=defect_present,
            finding_type=finding_type,
            predicted_categories=agg_cats,
            category_probabilities=agg_probs,
            severity=agg_sev,
            evidence=agg_evidence,
            explanation=explanation,
            section_results=section_results,
            total_inference_ms=total_ms,
        )
