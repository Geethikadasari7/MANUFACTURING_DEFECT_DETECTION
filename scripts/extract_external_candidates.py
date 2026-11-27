"""Extract and inspect candidate external evaluation records with zero overlap against v1 and v2."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR
from src.data.build_dataset import _map_defect_categories
from src.data.schema import normalize_for_dedup
from src.data.split_dataset import _canonical_tokens_for_grouping
from src.preprocessing.text_cleaner import clean_raw_text


def main() -> None:
    v1 = pd.read_csv(PROCESSED_DATA_DIR / "v1_archive" / "manufacturing_defects.csv", keep_default_na=False)
    v2 = pd.read_csv(PROCESSED_DATA_DIR / "manufacturing_defects.csv", keep_default_na=False)
    existing_norm = set(v1["text"].map(normalize_for_dedup)) | set(v2["text"].map(normalize_for_dedup))
    existing_canon = [_canonical_tokens_for_grouping(t) for t in pd.concat([v1["text"], v2["text"]]).unique()]

    def is_novel(text: str) -> bool:
        if normalize_for_dedup(text) in existing_norm:
            return False
        ct = _canonical_tokens_for_grouping(text)
        if not ct:
            return False
        max_j = max((len(ct & ec) / len(ct | ec) for ec in existing_canon if (ct | ec)), default=0.0)
        return max_j < 0.65

    candidates = []

    # 1. CPSC 2023+ Recalls (Public Domain)
    cpsc = json.load(open(RAW_DATA_DIR / "cpsc_recalls_2023plus.json", encoding="utf-8"))
    for idx, item in enumerate(cpsc):
        haz = " ".join(h.get("Name", "") for h in item.get("Hazards", []))
        haz = clean_raw_text(haz)
        if len(haz.split()) < 8 or len(haz) > 360:
            continue
        hl = haz.lower()
        # Focus on genuine manufacturing/material/structural/equipment/process/compliance defects
        if not any(k in hl for k in ("crack", "corros", "weld", "fracture", "overheat", "leak", "misalign", "bearing", "lead", "moisture", "thickness", "contamin", "violate", "fail to meet", "detach", "separate", "short circuit", "wiring")):
            continue
        if not is_novel(haz):
            continue
        cats, _ = _map_defect_categories(haz)
        if "lead" in hl and "Material Defects" not in cats:
            cats.append("Material Defects")
        if "violate" in hl and "Quality and Compliance Deviations" not in cats:
            cats.append("Quality and Compliance Deviations")
        if ("weld" in hl or "heat-treat" in hl or "curing" in hl) and "Process Defects" not in cats:
            cats.append("Process Defects")
        if ("short circuit" in hl or "wiring" in hl or "battery" in hl or "overheat" in hl) and "Machine and Equipment Failures" not in cats:
            cats.append("Machine and Equipment Failures")
        if not cats:
            continue
        candidates.append({
            "ext_id": f"CPSC_{item.get('RecallNumber', idx)}",
            "source": "CPSC_Recalls (Public Domain)",
            "text": haz,
            "proposed_labels": "; ".join(cats),
            "defect_present": "Yes",
        })

    # 2. NHTSA Vehicle Manufacturing Recalls (Public Domain)
    nhtsa = json.load(open(RAW_DATA_DIR / "nhtsa_recalls.json", encoding="utf-8"))
    for idx, item in enumerate(nhtsa):
        summ = clean_raw_text(str(item.get("Summary", "")))
        if len(summ.split()) < 10 or len(summ) > 400:
            continue
        sl = summ.lower()
        if "software" in sl and not any(k in sl for k in ("weld", "leak", "crack", "fracture", "heat-treat", "bolt", "bearing")):
            continue
        if not is_novel(summ):
            continue
        cats, _ = _map_defect_categories(summ)
        if ("heat-treat" in sl or "weld" in sl or "improperly" in sl) and "Process Defects" not in cats:
            cats.append("Process Defects")
        if ("fracture" in sl or "crack" in sl) and "Surface Defects" not in cats:
            cats.append("Surface Defects")
        if not cats:
            cats = ["Machine and Equipment Failures"]
        candidates.append({
            "ext_id": f"NHTSA_{item.get('NHTSACampaignNumber', idx)}",
            "source": "NHTSA_Recalls (Public Domain)",
            "text": summ,
            "proposed_labels": "; ".join(cats),
            "defect_present": "Yes",
        })

    # 3. Unseen MaintNet Normal Inspection Logs
    df = pd.read_excel(RAW_DATA_DIR / "maintnet" / "cleaned_maintnet.xlsx").iloc[1:].reset_index(drop=True)
    df.columns = ["id", "problem", "action", "combined", "edit"]
    for idx, row in df.iterrows():
        act = clean_raw_text(str(row.get("action", "")))
        al = act.lower()
        if len(al.split()) >= 5 and any(k in al for k in ("no leaks", "no defect", "ops check good", "within limits", "no cracks", "indicated normal", "leak check good")) and not any(k in al for k in ("replaced", "found crack", "failed", "leaking")):
            if is_novel(act):
                candidates.append({
                    "ext_id": f"MNET_NORM_{row.get('id', idx)}",
                    "source": "MaintNet_HeldOut_Normal",
                    "text": act,
                    "proposed_labels": "NO_DEFECT",
                    "defect_present": "No",
                })

    # 4. Unseen MaintIE Gold Routine Normal Inspections
    gold = json.load(open(RAW_DATA_DIR / "maintie" / "gold_release.json", encoding="utf-8"))
    for idx, item in enumerate(gold):
        if any("Undesirable" in e.get("type", "") for e in item.get("entities", [])):
            continue
        txt = clean_raw_text(item.get("text", ""))
        tl = txt.lower()
        if len(tl.split()) >= 5 and any(k in tl for k in ("inspection", "inspect ", "greasing", "sample ", "calibrate", "adjust ")) and not any(k in tl for k in ("repair", "broken", "leak", "crack", "fault", "worn", "tbc")):
            if is_novel(txt):
                candidates.append({
                    "ext_id": f"MIE_NORM_{idx}",
                    "source": "MaintIE_Gold_HeldOut_Normal",
                    "text": txt,
                    "proposed_labels": "NO_DEFECT",
                    "defect_present": "No",
                })

    cand_df = pd.DataFrame(candidates).drop_duplicates(subset=["text"]).reset_index(drop=True)
    print("Total external candidates:", len(cand_df))
    print(cand_df["source"].value_counts())
    cand_df.to_csv("data/external/external_candidates_raw.csv", index=False)


if __name__ == "__main__":
    main()
