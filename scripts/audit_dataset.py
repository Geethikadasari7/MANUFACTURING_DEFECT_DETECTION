"""Comprehensive Phase 2 audit script for data/processed/manufacturing_defects.csv and its splits."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DEFECT_CATEGORIES, PROCESSED_DATA_DIR, ROOT_DIR
from src.data.schema import encode_defect_labels, normalize_for_dedup


def find_near_duplicates(texts: list[str], threshold: float = 0.80) -> list[tuple[int, int, float]]:
    token_sets = [set(normalize_for_dedup(t).split()) for t in texts]
    inv = defaultdict(list)
    for i, ts in enumerate(token_sets):
        if len(ts) < 5:
            continue
        for tok in ts:
            if len(tok) >= 4:
                inv[tok].append(i)

    checked = set()
    hits = []
    for idxs in inv.values():
        if len(idxs) > 80:
            continue
        for a_i in range(len(idxs)):
            a = idxs[a_i]
            ta = token_sets[a]
            for b_i in range(a_i + 1, len(idxs)):
                b = idxs[b_i]
                pair = (min(a, b), max(a, b))
                if pair in checked:
                    continue
                checked.add(pair)
                tb = token_sets[b]
                if abs(len(ta) - len(tb)) > 4:
                    continue
                union = len(ta | tb)
                if union == 0:
                    continue
                j = len(ta & tb) / union
                if j >= threshold:
                    hits.append((pair[0], pair[1], round(j, 3)))
    return hits


def main() -> None:
    full_df = pd.read_csv(PROCESSED_DATA_DIR / "manufacturing_defects.csv")
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DATA_DIR / "val.csv")
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test.csv")

    print("=== 1. SHAPE & MISSING VALUES ===")
    print("Full:", full_df.shape, "Train:", train_df.shape, "Val:", val_df.shape, "Test:", test_df.shape)
    print("Missing values per column:\n", full_df.isna().sum())

    print("\n=== 2. EXACT & NEAR-DUPLICATE CHECK ===")
    full_norm = full_df["text"].map(normalize_for_dedup)
    print("Exact normalized duplicates in full:", int(full_norm.duplicated().sum()))
    tr_n = set(train_df["text"].map(normalize_for_dedup))
    va_n = set(val_df["text"].map(normalize_for_dedup))
    te_n = set(test_df["text"].map(normalize_for_dedup))
    print("Cross-split exact overlaps (tr-va, tr-te, va-te):", len(tr_n & va_n), len(tr_n & te_n), len(va_n & te_n))

    near_all = find_near_duplicates(full_df["text"].tolist(), threshold=0.80)
    # Check cross-split near duplicates (Jaccard >= 0.80)
    id_to_split = {}
    for sid in train_df["sample_id"]:
        id_to_split[sid] = "train"
    for sid in val_df["sample_id"]:
        id_to_split[sid] = "val"
    for sid in test_df["sample_id"]:
        id_to_split[sid] = "test"

    cross_near = []
    for a, b, j in near_all:
        sa = id_to_split[full_df.loc[a, "sample_id"]]
        sb = id_to_split[full_df.loc[b, "sample_id"]]
        if sa != sb:
            cross_near.append((sa, sb, j, full_df.loc[a, "text"][:80], full_df.loc[b, "text"][:80]))
    print("Within+cross near-dups (J>=0.80):", len(near_all), "| Cross-split near-dups (J>=0.80):", len(cross_near))
    for item in cross_near[:10]:
        print("  CROSS NEAR-DUP:", item)

    print("\n=== 3. SEVERITY & CONSISTENCY CHECKS ===")
    print(pd.crosstab(full_df["defect_present"], full_df["severity"]))
    sev_bad = full_df[(full_df["defect_present"] != "Yes") & (full_df["severity"] != "Unknown")]
    sev_yes_unk = full_df[(full_df["defect_present"] == "Yes") & (full_df["severity"] == "Unknown")]
    print("Non-defect with non-Unknown severity:", len(sev_bad), "| Defect with Unknown severity:", len(sev_yes_unk))

    print("\n=== 4. OPENFDA RECALL LABEL VALIDITY AUDIT ===")
    fda = full_df[full_df["annotation_source"].str.contains("OpenFDA", na=False)]
    print("OpenFDA count:", len(fda))
    # Identify non-manufacturing-defect OpenFDA categories (software bugs, regulatory clearance, labeling/IFU, shipping/storage)
    sw_mask = fda["text"].str.contains(r"\b(software|firmware|algorithm|display|screen|user interface|gui|app|calculation|510\(k\)|clearance|cleared|marketing authorization|instructions for use|ifu|typo|misspell|shipping|cold chain)\b", case=False, regex=True)
    print("OpenFDA records mentioning software/regulatory/IFU/typo/shipping:", int(sw_mask.sum()))
    for _, r in fda[sw_mask].head(12).iterrows():
        print(f"  [{r['sample_id']}] Labels={r['defect_labels']} | Text={r['text'][:140]}")

    print("\n=== 5. CURATED / SYNTHETIC VS EXTERNAL SOURCE ATTRIBUTION ===")
    print(full_df["annotation_source"].value_counts())

    print("\n=== 6. MAINTIE / MAINTNET SAMPLE LABEL CHECK ===")
    for src in ["MaintIE_Gold (MIT)", "MaintIE_Silver (MIT)", "Cleaned_MaintNet (Akhbardeh et al., 2020)"]:
        sub = full_df[full_df["annotation_source"] == src]
        print(f"\nSource: {src} (n={len(sub)})")
        for _, r in sub.sample(min(5, len(sub)), random_state=42).iterrows():
            print(f"  [{r['sample_id']}] present={r['defect_present']} sev={r['severity']} labels={r['defect_labels']} | {r['text'][:110]}")


if __name__ == "__main__":
    main()
