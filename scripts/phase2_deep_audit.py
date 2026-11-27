"""Phase 2 deep inspection: near-duplicates across splits and OpenFDA recall categorization."""

from __future__ import annotations

import glob
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.audit_dataset import find_near_duplicates
from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR
from src.preprocessing.text_cleaner import clean_raw_text


def classify_openfda_nature(text: str, root_cause: str) -> str:
    tl = text.lower()
    rl = root_cause.lower()

    if any(k in tl for k in ("software", "firmware", "algorithm", "user interface", "displaying", "screen", "programmers", "multi-phase helical")):
        return "Software Defect"
    if "software design" in rl and "manufacturing" not in rl:
        return "Software Defect"

    if any(k in tl for k in ("510(k)", "pre-market", "emergency use authorization", "cleared", "instructions for use", "ifu", "labeling", "label", "incorrectly states", "lidstock", "missing barcode")):
        if not any(k in tl for k in ("weld", "crack", "leak", "steril", "delaminat", "contamin", "kink", "ovaliz", "break", "misalign", "concentration")):
            return "Regulatory / Documentation Issue"
    if any(k in rl for k in ("labeling", "marketing application")):
        return "Regulatory / Documentation Issue"

    if any(k in tl for k in ("weld", "sterility", "sterile", "delaminat", "contamin", "kink", "ovaliz", "break off", "detach", "leak", "misaligned during manufacturing", "concentration", "crack", "packaging may be compromised", "qc shifts", "lot-to-lot", "moisture", "molded")):
        return "Manufacturing Defect"
    if any(k in rl for k in ("process control", "process change", "nonconforming material", "material/component contamination", "packaging change")):
        return "Manufacturing Defect"

    if "design" in rl or "component design" in rl:
        return "Design Defect"

    if "under investigation" in rl or rl in {"other", "none", ""}:
        return "Unknown / Ambiguous"

    return "Unknown / Ambiguous"


def main() -> None:
    arch = PROCESSED_DATA_DIR / "v1_archive"
    full = pd.read_csv(arch / "manufacturing_defects.csv", keep_default_na=False)
    tr = pd.read_csv(arch / "train.csv", keep_default_na=False)
    va = pd.read_csv(arch / "val.csv", keep_default_na=False)
    te = pd.read_csv(arch / "test.csv", keep_default_na=False)

    id_split = {s: "train" for s in tr["sample_id"]}
    id_split.update({s: "val" for s in va["sample_id"]})
    id_split.update({s: "test" for s in te["sample_id"]})

    near = find_near_duplicates(full["text"].tolist(), threshold=0.80)
    cross = []
    for a, b, j in near:
        sa = id_split[full.loc[a, "sample_id"]]
        sb = id_split[full.loc[b, "sample_id"]]
        if sa != sb:
            cross.append({
                "split_a": sa,
                "split_b": sb,
                "jaccard": j,
                "id_a": full.loc[a, "sample_id"],
                "id_b": full.loc[b, "sample_id"],
                "source_a": full.loc[a, "annotation_source"],
                "source_b": full.loc[b, "annotation_source"],
                "text_a": full.loc[a, "text"],
                "text_b": full.loc[b, "text"],
            })

    print(f"Cross-split near-duplicates (J>=0.80): {len(cross)}")
    for idx, c in enumerate(cross, 1):
        print(f"  {idx:2d}. {c['split_a']}<->{c['split_b']} J={c['jaccard']} [{c['source_a']} | {c['source_b']}]")
        print(f"      A ({c['id_a']}): {c['text_a']}")
        print(f"      B ({c['id_b']}): {c['text_b']}")

    # Match OpenFDA rows back to raw root_cause_description
    raw_items = []
    for fp in sorted(glob.glob(str(RAW_DATA_DIR / "openfda_*.json"))):
        try:
            d = json.load(open(fp, encoding="utf-8"))
        except Exception:
            continue
        raw_items.extend(d if isinstance(d, list) else d.get("results", []))
    text_to_rc = {}
    for item in raw_items:
        txt = clean_raw_text(str(item.get("reason_for_recall", "")))
        rc = clean_raw_text(str(item.get("root_cause_description", "")))
        text_to_rc[txt] = (rc, item.get("recall_number", ""))

    fda = full[full["annotation_source"].str.contains("OpenFDA")]
    nature_counts = Counter()
    nature_examples = {}
    for _, row in fda.iterrows():
        rc, rnum = text_to_rc.get(row["text"], ("", ""))
        nat = classify_openfda_nature(row["text"], rc)
        nature_counts[nat] += 1
        nature_examples.setdefault(nat, []).append((row["sample_id"], rc, row["defect_labels"], row["text"][:140]))

    print("\nOpenFDA Recall Nature Breakdown (n=326):")
    for nat, cnt in nature_counts.most_common():
        print(f"  {nat}: {cnt}")
        for ex in nature_examples[nat][:3]:
            print(f"    ex: [{ex[0]}] rc='{ex[1]}' labels='{ex[2]}' | {ex[3]}")

    Path("reports").mkdir(exist_ok=True)
    with open("reports/phase2_audit_details.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "cross_split_near_duplicates": cross,
                "openfda_nature_counts": dict(nature_counts),
                "openfda_examples": nature_examples,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
