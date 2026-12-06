"""Build, harmonize, validate, and split the MANUFACTURING_DEFECT_DETECTION dataset from public & curated sources.

Independently developed and maintained for Deep Learning-Based Defect Detection in Manufacturing.
"""

from __future__ import annotations

import glob
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from src.config import (
    ANNOTATIONS_DIR,
    DATASET_COLUMNS,
    DEFECT_CATEGORIES,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RAW_DATA_DIR,
)
from src.data.schema import normalize_for_dedup, validate_dataset
from src.data.split_dataset import stratified_group_split
from src.preprocessing.text_cleaner import clean_raw_text


def _map_defect_categories(text: str, extra_hint: str = "") -> Tuple[List[str], List[str]]:
    """Map real industrial maintenance/recall text + entity hints to the 6 defect categories."""
    combined = f"{text} {extra_hint}".lower()
    cats: List[str] = []
    evidence_hits: List[str] = []

    rules: List[Tuple[str, str]] = [
        (
            "Surface Defects",
            r"\b(crack(?:ed|s|ing)?|scratch(?:es|ed)?|dent(?:s|ed)?|pitting|corro(?:sion|ded)|rust(?:ed|ing)?|chaf(?:ed|ing)|blister(?:s)?|peel(?:ing)?|flak(?:ing|ed)|burr(?:s)?|discolor(?:ed|ation)?|poor finishing|worn out|surface wear|scuff|gouging|chatter marks?)\b",
        ),
        (
            "Dimensional Defects",
            r"\b(misalign(?:ed|ment)?|out of alignment|not within tolerance|out[- ]of[- ]tolerance|tolerance|dimension(?:al)?|warped|warpage|ovaliz(?:e|ed)|kink(?:ed|ing)?|bent|diameter|thickness|width|length|clearance|runout|oversized|undersized|incorrect size)\b",
        ),
        (
            "Material Defects",
            r"\b(contaminat(?:ed|ion)|impurit(?:y|ies)|moisture|foreign particles?|foreign matter|foreign material|porosity|voids|delaminat(?:ed|ion)|brittle|wrong alloy|incorrect material|nonconforming material|composition|fouled|plugged|dust|particulate|degraded material)\b",
        ),
        (
            "Machine and Equipment Failures",
            r"\b(leak(?:ing|age|s)?|overheat(?:ing|ed)?|vibrat(?:ing|ion)|bearing(?:s)?|unserviceable|not working|doesn't work|malfunction|seized|jammed|broken|shot|loose|pump|motor|cylinder|valve|hose|compressor|alternator|thermostat|sensor fault|wear on)\b",
        ),
        (
            "Process Defects",
            r"\b(temperature\s+(?:fault|error|spike|exceed|below|above|high|low|reached|deviation)|pressure\s+(?:fault|drop|spike|exceed|low|high|deviation)|over[- ]?pressure|weld defect|improperly formed weld|curing|under[- ]cured|mixing ratio|processing time|process control|calibration error|compression check.*zero|low compression|improper seal(?:ing)?|heat[- ]seal)\b",
        ),
        (
            "Quality and Compliance Deviations",
            r"\b(sterility|fail(?:ed|ure)?\s+(?:to\s+meet|inspection|test|spec)|non[- ]?conform(?:ance|ing)|labeling|label mix|mislabel|missing.*label|documentation|out of spec|specification|incorrect weight|rejected|non[- ]?compliant|below.*standard)\b",
        ),
    ]

    for cat, pat in rules:
        if re.search(pat, combined, flags=re.IGNORECASE):
            cats.append(cat)
            orig_m = re.search(pat, text, flags=re.IGNORECASE)
            if orig_m:
                evidence_hits.append(orig_m.group(0))

    return cats, evidence_hits


def _infer_severity(text: str, cats: List[str], default: str = "Medium") -> str:
    lower = text.lower()
    if any(
        k in lower
        for k in (
            "critical", "safety", "fail", "failed", "failure", "unserviceable", "broken",
            "cracked", "crack", "overheat", "sterility", "contamination", "recall", "zero psi",
            "killed engine", "lose power", "detach", "rupture", "exceed", "rejected",
            "collapsed bearing", "bad ", "severe", "corros",
        )
    ):
        return "High"
    if any(
        k in lower
        for k in (
            "minor", "slight", "negligible", "cosmetic", "superficial", "scuff",
            "tarnish", "squeak", "marginal", "loose", "chafing", "chafed",
            "worn", "bent", "indicator light", "dash light", "cabin", "door", "step",
        )
    ):
        return "Low"
    if len(cats) >= 2:
        return "High"
    return default


def _extract_maintie_records() -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    maintie_dir = RAW_DATA_DIR / "maintie"
    files = [
        (maintie_dir / "gold_release.json", "MaintIE_Gold (MIT)", False),
        (maintie_dir / "silver_release.json", "MaintIE_Silver (MIT)", True),
    ]

    for fpath, src_label, is_silver in files:
        if not fpath.exists():
            continue
        with open(fpath, encoding="utf-8") as f:
            data = json.load(f)
        for idx, item in enumerate(data):
            raw_text = str(item.get("text", "")).strip()
            cleaned = clean_raw_text(raw_text)
            words = cleaned.split()
            if len(words) < 4 or len(words) > 45:
                continue
            if cleaned.lower().startswith("unit ") and len(words) <= 4:
                continue

            entities = item.get("entities", [])
            if is_silver:
                state_spans = [
                    " ".join(item["tokens"][e["start"]:e["end"]])
                    for e in entities
                    if e.get("type") == "State"
                ]
            else:
                state_spans = [
                    " ".join(item["tokens"][e["start"]:e["end"]])
                    for e in entities
                    if "Undesirable" in e.get("type", "")
                ]

            lower = cleaned.lower()
            if state_spans:
                cats, ev_hits = _map_defect_categories(cleaned, " ".join(state_spans))
                if not cats:
                    # Only include uncategorized state items if clearly undesirable
                    if any(w in lower for w in ("fault", "fail", "broken", "leak", "worn", "crack", "damage", "error")):
                        cats = ["Machine and Equipment Failures"]
                    else:
                        continue
                ev_str = "; ".join(dict.fromkeys(ev_hits or state_spans))[:180]
                sev = _infer_severity(cleaned, cats, default="Medium")
                records.append(
                    {
                        "text": cleaned,
                        "source_type": "Maintenance work order",
                        "product_type": "Industrial equipment",
                        "machine": "Plant asset",
                        "defect_labels": "; ".join(cats),
                        "defect_present": "Yes",
                        "severity": sev,
                        "evidence_text": ev_str,
                        "annotation_source": src_label,
                        "group_id": f"maintie_{fpath.stem}_{idx}",
                    }
                )
            else:
                if any(k in lower for k in ("tbc", "awaiting", "tbd")):
                    # Avoid labeling confirmed defects marked TBC (e.g. 'replace leaking steering cylinder TBC') as Unknown
                    if any(w in lower for w in ("leak", "crack", "broken", "fault", "worn", "damage", "overheat", "unserviceable")):
                        continue
                    records.append(
                        {
                            "text": cleaned,
                            "source_type": "Maintenance work order",
                            "product_type": "Industrial equipment",
                            "machine": "Plant asset",
                            "defect_labels": "None",
                            "defect_present": "Unknown",
                            "severity": "Unknown",
                            "evidence_text": "",
                            "annotation_source": src_label,
                            "group_id": f"maintie_{fpath.stem}_{idx}",
                        }
                    )
                elif any(
                    k in lower
                    for k in (
                        "inspection", "inspect ", "greasing", "sample ", "service",
                        "recalibrate", "calibrate", "adjust ", "clean ", "wash ",
                    )
                ) and not any(k in lower for k in ("repair", "broken", "leak", "crack", "fault", "worn")):
                    records.append(
                        {
                            "text": cleaned,
                            "source_type": "Maintenance work order",
                            "product_type": "Industrial equipment",
                            "machine": "Plant asset",
                            "defect_labels": "None",
                            "defect_present": "No",
                            "severity": "Unknown",
                            "evidence_text": "",
                            "annotation_source": src_label,
                            "group_id": f"maintie_{fpath.stem}_{idx}",
                        }
                    )
    return records


def _extract_maintnet_records() -> List[Dict[str, object]]:
    xlsx_path = RAW_DATA_DIR / "maintnet" / "cleaned_maintnet.xlsx"
    if not xlsx_path.exists():
        return []
    df = pd.read_excel(xlsx_path).iloc[1:].reset_index(drop=True)
    df.columns = ["id", "problem", "action", "combined", "edit"]

    records: List[Dict[str, object]] = []
    for idx, row in df.iterrows():
        prob = clean_raw_text(str(row.get("problem", "")))
        act = clean_raw_text(str(row.get("action", "")))
        rec_id = str(row.get("id", idx))

        if len(prob.split()) >= 5:
            cats, ev_hits = _map_defect_categories(prob)
            if cats:
                records.append(
                    {
                        "text": prob,
                        "source_type": "Maintenance logbook",
                        "product_type": "Aircraft mechanical assembly",
                        "machine": "Engine / Airframe system",
                        "defect_labels": "; ".join(cats),
                        "defect_present": "Yes",
                        "severity": _infer_severity(prob, cats, default="Medium"),
                        "evidence_text": "; ".join(dict.fromkeys(ev_hits))[:180],
                        "annotation_source": "Cleaned_MaintNet (Akhbardeh et al., 2020)",
                        "group_id": f"maintnet_{rec_id}",
                    }
                )

        act_lower = act.lower()
        if (
            len(act.split()) >= 5
            and any(
                k in act_lower
                for k in (
                    "no leaks noted", "no defects noted", "no defect", "no cracks found",
                    "ops and leak check good", "indicated normal", "mixture ok",
                    "checked good", "within limits", "no external leaks",
                )
            )
            and not any(k in act_lower for k in ("found crack", "replaced", "failed", "broken", "leaking"))
        ):
            records.append(
                {
                    "text": act,
                    "source_type": "Inspection sign-off log",
                    "product_type": "Aircraft mechanical assembly",
                    "machine": "Engine / Airframe system",
                    "defect_labels": "None",
                    "defect_present": "No",
                    "severity": "Unknown",
                    "evidence_text": "",
                    "annotation_source": "Cleaned_MaintNet (Akhbardeh et al., 2020)",
                    "group_id": f"maintnet_act_{rec_id}",
                }
            )
    return records


def _extract_openfda_records() -> List[Dict[str, object]]:
    files = sorted(glob.glob(str(RAW_DATA_DIR / "openfda_*.json")))
    raw_items: List[dict] = []
    for fpath in files:
        try:
            with open(fpath, encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue
        if isinstance(data, list):
            raw_items.extend(data)
        elif isinstance(data, dict) and "results" in data:
            raw_items.extend(data["results"])

    records: List[Dict[str, object]] = []
    for idx, item in enumerate(raw_items):
        reason = clean_raw_text(str(item.get("reason_for_recall", "")))
        root_cause = clean_raw_text(str(item.get("root_cause_description", "")))
        product = clean_raw_text(str(item.get("product_description", "")))[:80]
        if len(reason.split()) < 6 or len(reason) > 450:
            continue

        rl = reason.lower()
        rcl = root_cause.lower()

        # Phase 2 justified filtering: exclude pure software/firmware recalls and non-manufacturing design recalls
        if any(k in rl for k in ("software", "firmware", "algorithm", "user interface", "displaying", "programmers", "multi-phase helical")):
            continue
        if "software design" in rcl and "manufacturing" not in rcl:
            continue
        has_mfg_signal = any(
            k in rl
            for k in (
                "weld", "crack", "leak", "steril", "delaminat", "contamin", "kink", "ovaliz",
                "break off", "detach", "misaligned during manufacturing", "concentration",
                "packaging may be compromised", "moisture", "molded", "lot-to-lot",
            )
        ) or any(
            k in rcl
            for k in ("process control", "process change", "nonconforming material", "material/component contamination", "packaging change")
        )
        if ("design" in rcl or "component design" in rcl) and not has_mfg_signal:
            continue

        # Ambiguous / under investigation without confirmed physical defect -> Unknown
        if "under investigation" in rcl and not has_mfg_signal:
            records.append(
                {
                    "text": reason,
                    "source_type": "Product quality recall report",
                    "product_type": product or "Manufactured medical device",
                    "machine": "Production / QA line",
                    "defect_labels": "None",
                    "defect_present": "Unknown",
                    "severity": "Unknown",
                    "evidence_text": "",
                    "annotation_source": "OpenFDA_Device_Recalls (Public Domain)",
                    "group_id": f"openfda_{item.get('recall_number', idx)}",
                }
            )
            continue

        # Pure labeling/documentation/regulatory recalls -> Quality and Compliance Deviations only
        is_labeling_only = (
            any(k in rl for k in ("510(k)", "pre-market", "emergency use authorization", "cleared", "instructions for use", "ifu", "labeling", "label", "incorrectly states", "lidstock"))
            or any(k in rcl for k in ("labeling", "marketing application"))
        ) and not has_mfg_signal

        if is_labeling_only:
            cats = ["Quality and Compliance Deviations"]
            ev_hits = []
        else:
            cats, ev_hits = _map_defect_categories(reason, root_cause)
            if "process" in rcl and "Process Defects" not in cats:
                cats.append("Process Defects")
            if ("material" in rcl or "contamin" in rcl) and "Material Defects" not in cats:
                cats.append("Material Defects")
            if ("label" in rcl or "marketing" in rcl or "error" in rcl) and "Quality and Compliance Deviations" not in cats:
                cats.append("Quality and Compliance Deviations")
            if not cats:
                cats = ["Quality and Compliance Deviations"]

        cats = [c for c in DEFECT_CATEGORIES if c in cats]
        sev = _infer_severity(reason, cats, default="High")
        records.append(
            {
                "text": reason,
                "source_type": "Product quality recall report",
                "product_type": product or "Manufactured medical device",
                "machine": "Production / QA line",
                "defect_labels": "; ".join(cats),
                "defect_present": "Yes",
                "severity": sev,
                "evidence_text": "; ".join(dict.fromkeys(ev_hits))[:180] or reason[:120],
                "annotation_source": "OpenFDA_Device_Recalls (Public Domain)",
                "group_id": f"openfda_{item.get('recall_number', idx)}",
            }
        )
    return records


def _extract_curated_records() -> List[Dict[str, object]]:
    curated_path = ANNOTATIONS_DIR / "curated_manufacturing_reports.json"
    if not curated_path.exists():
        return []
    with open(curated_path, encoding="utf-8") as f:
        items = json.load(f)
    records: List[Dict[str, object]] = []
    for idx, item in enumerate(items):
        cats = item.get("defect_labels", [])
        records.append(
            {
                "text": clean_raw_text(item["text"]),
                "source_type": item.get("source_type", "Quality inspection report"),
                "product_type": item.get("product_type", "Manufactured component"),
                "machine": item.get("machine", "Production line"),
                "defect_labels": "; ".join(cats) if cats else "None",
                "defect_present": item["defect_present"],
                "severity": item.get("severity", "Unknown"),
                "evidence_text": item.get("evidence_text", ""),
                "annotation_source": "Curated_Domain_Calibration",
                "group_id": item.get("group_id", f"curated_{idx}"),
            }
        )
    return records


def _balance_corpus(df: pd.DataFrame, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Keep all rarer-category, multi-label, curated, and Unknown samples while capping dominant classes."""
    rare_cats = [
        "Dimensional Defects",
        "Material Defects",
        "Process Defects",
        "Surface Defects",
        "Quality and Compliance Deviations",
    ]
    has_rare = df["defect_labels"].apply(lambda s: any(rc in str(s) for rc in rare_cats))
    is_unknown = df["defect_present"] == "Unknown"
    is_multi = df["defect_labels"].apply(lambda s: ";" in str(s))

    keep_mask = (df["annotation_source"] == "Curated_Domain_Calibration") | has_rare | is_unknown | is_multi
    priority_df = df[keep_mask]

    # Sample Machine-only defect records and Normal records for balanced training
    rem_df = df[~keep_mask]
    mach_only = rem_df[rem_df["defect_present"] == "Yes"].sample(
        n=min(420, int((rem_df["defect_present"] == "Yes").sum())),
        random_state=seed,
    )
    normal_df = rem_df[rem_df["defect_present"] == "No"].sample(
        n=min(700, int((rem_df["defect_present"] == "No").sum())),
        random_state=seed,
    )

    balanced = pd.concat([priority_df, mach_only, normal_df], ignore_index=True)
    return balanced.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def build_and_split_dataset(output_dir: Path = PROCESSED_DATA_DIR, seed: int = RANDOM_SEED) -> Dict[str, object]:
    """Assemble all sources, deduplicate, balance, validate schema, and produce 70/15/15 splits."""
    all_records: List[Dict[str, object]] = []
    all_records.extend(_extract_curated_records())
    all_records.extend(_extract_maintie_records())
    all_records.extend(_extract_maintnet_records())
    all_records.extend(_extract_openfda_records())

    raw_df = pd.DataFrame(all_records)
    raw_df["_norm"] = raw_df["text"].map(normalize_for_dedup)
    raw_df = raw_df[raw_df["_norm"].str.len() > 8]
    raw_df = raw_df.drop_duplicates(subset=["_norm"]).drop(columns=["_norm"]).reset_index(drop=True)

    balanced_df = _balance_corpus(raw_df, seed=seed)
    balanced_df.insert(0, "sample_id", [f"MS_{i+1:05d}" for i in range(len(balanced_df))])

    audit = validate_dataset(balanced_df[DATASET_COLUMNS])

    train_df, val_df, test_df = stratified_group_split(
        balanced_df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=seed
    )

    full_clean = balanced_df[DATASET_COLUMNS]
    train_clean = train_df[DATASET_COLUMNS]
    val_clean = val_df[DATASET_COLUMNS]
    test_clean = test_df[DATASET_COLUMNS]

    output_dir.mkdir(parents=True, exist_ok=True)
    full_clean.to_csv(output_dir / "manufacturing_defects.csv", index=False)
    train_clean.to_csv(output_dir / "train.csv", index=False)
    val_clean.to_csv(output_dir / "val.csv", index=False)
    test_clean.to_csv(output_dir / "test.csv", index=False)

    summary = {
        "full_audit": audit,
        "train_audit": validate_dataset(train_clean),
        "val_audit": validate_dataset(val_clean),
        "test_audit": validate_dataset(test_clean),
    }
    with open(output_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
