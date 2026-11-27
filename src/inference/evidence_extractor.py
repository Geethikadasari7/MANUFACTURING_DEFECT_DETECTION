"""Deterministic evidence span extraction, contextual status cues, and template explanations."""

from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

from src.config import DEFECT_CATEGORIES

# Domain cue patterns used strictly to locate supporting spans ALREADY present in the input text
# when a category is predicted (never to invent absent evidence or override trained model scores).
CATEGORY_EVIDENCE_PATTERNS: Dict[str, List[str]] = {
    "Surface Defects": [
        r"(?:several\s+|multiple\s+|visible\s+|deep\s+|minor\s+|surface\s+)?(?:scratch(?:es|ed)?|crack(?:s|ed|ing)?|dent(?:s|ed)?|pitting|corro(?:sion|ded)|rust(?:ed|ing)?|chaf(?:ed|ing)|blister(?:s|ing)?|chip(?:ped|ping)?|peel(?:ing)?|burr(?:s)?|discolor(?:ation|ed)|surface\s+irregularit(?:y|ies)|poor\s+finishing|finish\s+defect|worn\s+out|wear\s+marks?)",
    ],
    "Dimensional Defects": [
        r"(?:incorrect|wrong|out[- ]of[- ]tolerance|exceed(?:s|ing)?\s+(?:the\s+)?(?:specified\s+)?tolerance|outside\s+tolerance|not\s+within\s+tolerance|dimensional\s+deviation(?:s)?|misalign(?:ed|ment)|warped|warpage|ovaliz(?:e|ed)|bent|thickness|width|length|diameter|clearance|gap)\b[^.;,]*",
    ],
    "Material Defects": [
        r"(?:excessive\s+moisture|moisture\s+content|foreign\s+particles?|contaminat(?:ed|ion)|impurit(?:y|ies)|wrong\s+alloy|incorrect\s+(?:material\s+)?composition|brittle|porosity|voids|delaminat(?:ed|ion)|degraded\s+material|raw\s+material[^.;,]*unsuitable|inconsistent\s+material\s+propert(?:y|ies))",
    ],
    "Machine and Equipment Failures": [
        r"(?:motor\s+overheating|overheat(?:ing|ed)?|bearing\s+failure|bearings?\s+(?:are\s+)?(?:shot|worn|seized|damaged|loose)|excessive\s+vibration|vibrat(?:ing|ion)|mechanical\s+wear|equipment\s+malfunction|hydraulic\s+(?:system\s+)?leak(?:age|ing)?|leaking\s+(?:oil|fuel|air|coolant|hydraulic|fluid)|seal\s+leak(?:ing)?|pump\s+(?:fault|failure)|sensor\s+fault|not\s+working|unserviceable|broken|seized|jammed)",
    ],
    "Process Defects": [
        r"(?:temperature\s+(?:reached|deviation|fault|error|exceed(?:s|ed|ing)?)|exceeding\s+(?:the\s+)?(?:specified\s+)?operating\s+limit|excessive\s+pressure|low\s+pressure|pressure\s+(?:drop|spike|deviation)|improper\s+processing\s+time|incorrect\s+mixing\s+ratio(?:s)?|inadequate\s+curing|under[- ]cured|weld\s+defect|improperly\s+formed\s+weld|incorrect\s+(?:production\s+)?parameters?|feed\s+rate\s+error)",
    ],
    "Quality and Compliance Deviations": [
        r"(?:fail(?:ed|ure\s+to\s+meet)\s+(?:specifications?|inspection|sterility|quality\s+standards?|requirements?)|below\s+(?:the\s+)?acceptable\s+(?:production\s+)?standard|non[- ]conformance|non[- ]compliant|incorrect\s+(?:product\s+)?weight|missing\s+(?:quality\s+)?(?:requirements?|documentation|label(?:ing)?)|incomplete\s+(?:quality\s+)?documentation|rejected\s+lot|out\s+of\s+spec(?:ification)?)",
    ],
}

NEGATION_CUES = (
    "no defect",
    "no defects",
    "zero defects",
    "zero foreign",
    "zero contamination",
    "none were found",
    "none found",
    "no leaks",
    "no cracks",
    "no scratches",
    "no damage",
    "no contamination",
    "no impurities",
    "no moisture",
    "no foreign particles",
    "without defects",
    "free of defects",
    "passed inspection",
    "passed dimensional inspection",
    "complied with",
    "within tolerance",
    "within specification",
    "ops check good",
    "checked ok",
    "indicated normal",
)

HISTORICAL_CUES = (
    "previous batch",
    "prior batch",
    "last week",
    "last month",
    "previously",
    "historically",
    "in the earlier run",
    "past inspection",
)

RESOLVED_CUES = (
    "resolved",
    "rectified",
    "repaired and verified",
    "reworked and passed",
    "corrective action completed",
    "issue closed",
    "no longer present",
    "verified normal after repair",
)

HYPOTHETICAL_CUES = (
    "if ",
    "would occur",
    "would cause",
    "could cause",
    "could occur",
    "hypothetical",
    "training guideline",
    "preventive check",
    "what-if",
    "should a defect",
    "potential scenario",
)

UNCERTAIN_CUES = (
    "insufficient information",
    "insufficient data",
    "pending investigation",
    "to be confirmed",
    "tbc",
    "tbd",
    "inconclusive",
    "unclear",
    "unable to determine",
    "awaiting lab",
    "further testing required",
    "suspect",
    "possibly",
)


def extract_evidence_spans(
    text: str,
    predicted_categories: Sequence[str],
    max_spans_per_category: int = 2,
) -> List[Dict[str, str]]:
    """Extract exact verbatim evidence substrings from input text for predicted categories."""
    if not text or not predicted_categories:
        return []

    clauses = [c.strip() for c in re.split(r"(?<=[.!?;])\s+", text) if c.strip()]
    evidence: List[Dict[str, str]] = []
    seen_pairs: set[Tuple[str, str]] = set()

    for cat in predicted_categories:
        patterns = CATEGORY_EVIDENCE_PATTERNS.get(cat, [])
        found_for_cat = 0
        for pat in patterns:
            for m in re.finditer(pat, text, flags=re.IGNORECASE):
                span = m.group(0).strip(" .,:;")
                if not span or len(span) < 3:
                    continue
                key = (cat, span.lower())
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    evidence.append({"category": cat, "span": span, "match_type": "Explicit"})
                    found_for_cat += 1
                if found_for_cat >= max_spans_per_category:
                    break
            if found_for_cat >= max_spans_per_category:
                break

        # Fallback: return the most relevant verbatim clause if no regex cue matched directly
        if found_for_cat == 0 and clauses:
            evidence.append(
                {
                    "category": cat,
                    "span": clauses[0][:180],
                    "match_type": "Inferred from section context",
                }
            )

    return evidence


def assess_context_status(
    text: str,
    category_probs: Dict[str, float],
    predicted_categories: Sequence[str],
    thresholds: Dict[str, float],
) -> Tuple[str, str]:
    """Determine defect_present ('Yes'|'No'|'Uncertain') and context finding type."""
    lower = text.lower().strip()
    words = lower.split()

    has_uncertain_cue = any(cue in lower for cue in UNCERTAIN_CUES)
    has_historical_cue = any(cue in lower for cue in HISTORICAL_CUES)
    has_resolved_cue = any(cue in lower for cue in RESOLVED_CUES)
    has_hypothetical_cue = any(cue in lower for cue in HYPOTHETICAL_CUES)
    has_negation_cue = any(cue in lower for cue in NEGATION_CUES)

    max_prob = max(category_probs.values()) if category_probs else 0.0
    # Check if any category sits in the borderline uncertainty band just below its threshold
    near_threshold = any(
        (thresholds[cat] - 0.14) <= prob < thresholds[cat]
        for cat, prob in category_probs.items()
    )

    if len(words) < 3 and not predicted_categories:
        return "Uncertain", "Insufficient Information"

    if has_uncertain_cue and not predicted_categories:
        return "Uncertain", "Uncertain Finding"

    if has_hypothetical_cue and any(w in lower for w in ("steady at", "remained stable", "verified nominal", "within limits")):
        return "No", "Hypothetical Scenario"

    if has_hypothetical_cue and not predicted_categories:
        return "No", "Hypothetical Scenario"

    if has_resolved_cue and not predicted_categories:
        return "No", "Resolved Historical Issue"

    if has_historical_cue and any(w in lower for w in ("current batch passed", "passed inspection", "today's delivery tested", "compliant with", "defect-free")):
        return "No", "Historical Reference (Current Batch Normal)"

    if predicted_categories:
        # Check sentence-by-sentence: only classify as Negated / Normal if NO sentence
        # reports an un-negated defect (prevents 'within tolerance' in sentence 2 from
        # suppressing 'visible scratches' in sentence 1).
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", lower) if s.strip()]
        if not sentences:
            sentences = [lower]
        active_defect_sentence = False
        for sent in sentences:
            sent_has_neg = any(cue in sent for cue in NEGATION_CUES)
            sent_has_hist = any(cue in sent for cue in HISTORICAL_CUES) and any(
                w in sent for w in ("passed", "compliant", "defect-free", "dry")
            )
            sent_has_contrast = any(w in sent for w in ("but ", "however", "except ", "although "))
            sent_has_defect_word = any(
                re.search(pat, sent, flags=re.IGNORECASE)
                for cat in predicted_categories
                for pat in CATEGORY_EVIDENCE_PATTERNS.get(cat, [])
            )
            if sent_has_defect_word and (not sent_has_neg or sent_has_contrast) and not sent_has_hist:
                active_defect_sentence = True
                break
        if not active_defect_sentence and has_negation_cue and not any(w in lower for w in ("but ", "however", "except ", "although ")):
            return "No", "Negated / Normal"
        if has_uncertain_cue and max_prob < 0.70:
            return "Uncertain", "Uncertain Finding"
        return "Yes", "Explicitly Stated Defect"

    if near_threshold or (0.35 <= max_prob < 0.50 and has_uncertain_cue):
        return "Uncertain", "Uncertain Finding"

    return "No", "Normal Operation"


def build_deterministic_explanation(
    defect_present: str,
    finding_type: str,
    predicted_categories: Sequence[str],
    severity: str,
    evidence: Sequence[Dict[str, str]],
) -> str:
    """Create a concise, factual explanation grounded strictly in model output and extracted spans."""
    if defect_present == "No":
        if finding_type == "Historical Reference (Current Batch Normal)":
            return "No active defect detected. The report references a historical issue while indicating current production passed inspection."
        if finding_type == "Resolved Historical Issue":
            return "No active defect detected. The report indicates the earlier issue has been resolved and verified."
        if finding_type == "Hypothetical Scenario":
            return "No active defect detected. The text describes a hypothetical or preventive condition rather than an observed failure."
        return "No manufacturing defect or process deviation is reported; the text indicates normal or compliant operation."

    if defect_present == "Uncertain":
        return (
            "Findings are uncertain or insufficient for a definitive defect determination. "
            "Human quality-engineer review is recommended before disposition."
        )

    cats_str = ", ".join(predicted_categories)
    ev_snippets = [f'"{item["span"]}" ({item["category"]})' for item in evidence[:3]]
    ev_text = "; ".join(ev_snippets) if ev_snippets else "the submitted technical description"
    return (
        f"Detected {cats_str} at {severity} severity based on {ev_text}."
    )
