# MANUFACTURING_DEFECT_DETECTION — Dataset Audit Report (Phase 2)

**Audited Artifacts:**
- `data/processed/manufacturing_defects.csv` (2,017 rows, 10 columns)
- `data/processed/train.csv` (1,406 rows, 69.7%)
- `data/processed/val.csv` (302 rows, 15.0%)
- `data/processed/test.csv` (309 rows, 15.3%)

---

## 1. Schema, Missing Values & Split Integrity

| Check | Result | Notes |
|---|---|---|
| Total Unique Records | 2,017 | Zero duplicate `sample_id` or normalized texts |
| Cross-Split Exact Overlaps | 0 | `train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0` |
| Cross-Split Near-Duplicates (`Jaccard >= 0.80`) | **30 pairs** | Splitter grouped at `Jaccard >= 0.85`; pairs at `0.80–0.84` (e.g., `left hand` vs `right hand`, `ENG` vs `ENGINE`, `unit N weekly service`) crossed splits |
| CSV `NaN` Parsing Issue | **598 rows** | `defect_labels="None"` and empty `evidence_text=""` parse as `NaN` under default `pandas.read_csv()` (`keep_default_na=True`) |
| Defect vs. Severity Consistency | Consistent (0 conflicts) | All 527 `No` and 71 `Unknown` rows have `severity="Unknown"`; all 1,419 `Yes` rows have `Low`/`Medium`/`High` |

---

## 2. Source Attribution & Licensing

| Annotation Source | Count | Share | License / Terms |
|---|---:|---:|---|
| `MaintIE_Silver (MIT)` | 760 | 37.7% | MIT License (`nlp-tlp/maintie`, LREC-COLING 2024) |
| `Cleaned_MaintNet (Akhbardeh et al., 2020)` | 656 | 32.5% | Open academic research dataset (COLING 2020) |
| `OpenFDA_Device_Recalls (Public Domain)` | 326 | 16.2% | U.S. Public Domain (`api.fda.gov`) |
| `MaintIE_Gold (MIT)` | 193 | 9.6% | MIT License (`nlp-tlp/maintie`) |
| `Curated_Domain_Calibration` | 82 | 4.1% | MIT License (this repository) |
| **External Public Sources Subtotal** | **1,935** | **95.9%** | Grounded in real industrial/regulatory corpora |
| **Curated / Synthetic Calibration** | **82** | **4.1%** | Separated explicitly via `annotation_source` |

---

## 3. Label & Severity Distribution

| Defect Category | Total | Train | Val | Test |
|---|---:|---:|---:|---:|
| Surface Defects | 572 | 400 | 86 | 86 |
| Machine and Equipment Failures | 524 | 367 | 79 | 78 |
| Quality and Compliance Deviations | 203 | 142 | 31 | 30 |
| Dimensional Defects | 127 | 89 | 19 | 19 |
| Process Defects | 121 | 85 | 18 | 18 |
| Material Defects | 94 | 66 | 14 | 14 |
| Multi-Label Reports (>= 2 categories) | 195 | 142 | 30 | 23 |
| Normal / No Defect (`defect_present="No"`) | 527 | 369 | 79 | 79 |
| Unknown (`defect_present="Unknown"`) | 71 | 49 | 11 | 11 |

**Severity Breakdown (Full):** `High` = 912, `Unknown` = 598, `Medium` = 337, `Low` = 170.

---

## 4. OpenFDA Recall Label Validity Audit (Critical Findings)

Auditing all **326** `OpenFDA_Device_Recalls` rows revealed that **36 records (11.0% of OpenFDA / 1.8% of full dataset)** represent **software anomalies, regulatory clearance gaps, IFU/labeling typos, or shipping/UI issues** rather than physical manufacturing defects:
- Examples of non-manufacturing recalls observed:
  - `MS_00113`: *"A software anomaly exists in the Centricity Universal Viewer study management feature..."* → labeled `Quality and Compliance Deviations`.
  - `MS_00150`: *"Distribution of COVID-19 Ag Rapid Test kits in the U.S. without an Emergency Use Authorization..."* → keyword `"kits"` / regulatory text triggered `Dimensional Defects; Quality and Compliance Deviations` (false positive on `Dimensional Defects`!).
  - `MS_00482`: *"Software issues may affect Spectral CT system(s)... wrong slice thickness..."* → image reconstruction software bug mapped to `Dimensional Defects`.
  - `MS_00363`: *"Final software load did not occur prior to shipment..."* → firmware/shipment omission mapped to `Quality and Compliance Deviations`.
- By contrast, genuine manufacturing recalls in OpenFDA (e.g., `MS_00300` *"Reports of vascular graft delamination"*, weld defects, catheter kinking/ovality, sterility packaging breaches) directly align with `Material Defects`, `Process Defects`, `Dimensional Defects`, and `Quality and Compliance Deviations`.

---

## 5. Identified Problems & Recommended Corrections

1. **Cross-Split Near-Duplicates (`30 pairs` at `Jaccard 0.80–0.84`)**:
   - *Cause*: `stratified_group_split()` clustered at `jaccard_threshold=0.85` and did not normalize domain abbreviations (`eng` vs `engine`, `cyl` vs `cylinder`, `left` vs `right`).
   - *Recommendation*: Lower near-duplicate clustering threshold to `0.75` and canonicalize `eng/engine`, `l/h`/`r/h` prior to group assignment in future dataset v2.
2. **OpenFDA Software / Regulatory Recall Noise (`36 rows`)**:
   - *Cause*: Regex mapping treated all OpenFDA device recalls as manufacturing defects without filtering out pure software/EUA/510(k)/IFU recalls.
   - *Recommendation*: Exclude software-only and regulatory-clearance-only recalls or introduce an explicit non-manufacturing exclusion filter during ingestion, and verify `Dimensional Defects` rules do not trigger on non-dimensional software terms (`slice thickness`).
3. **Rule-Derived Weak Supervision on Public Corpora**:
   - *Cause*: MaintIE Silver (`entities` only mark coarse `State`) and MaintNet do not ship with the 6-category manufacturing taxonomy; labels were mapped via deterministic pattern rules plus entity hints.
   - *Recommendation*: Conduct independent human audit on at least 200 stratified test/validation samples before publishing benchmark claims.
4. **Heuristic Severity Labels**:
   - *Cause*: MaintIE/MaintNet/OpenFDA lack standardized Low/Medium/High severity fields, so severity was derived via keyword heuristics.
   - *Recommendation*: Treat `severity_metrics` as a proxy benchmark on rule-derived targets until expert severity annotations are added.
5. **CSV `NaN` Parsing**:
   - *Cause*: Literal `"None"` in `defect_labels` is read as `NaN` by default in `pandas.read_csv()`.
   - *Recommendation*: Use `"NO_DEFECT"` instead of `"None"` or pass `keep_default_na=False` when loading CSVs (current `encode_defect_labels` safely handles `NaN`, so training/eval remain unaffected, but explicit `"NO_DEFECT"` is cleaner).

*Per experimental validation protocol, no labels in `data/processed/` were silently modified prior to evaluation.*
