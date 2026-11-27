# MANUFACTURING_DEFECT_DETECTION — Dataset Quality and Leakage Review (Phase 2)

**Immutable Archive Preserved:**
- Original v1 dataset & splits preserved in `data/processed/v1_archive/`
- Original v1 evaluation artifacts preserved in `experiments/results/v1_archive/`

---

## 1. Investigation of Cross-Split Near-Duplicates (`30` Pairs at Jaccard >= 0.80)

In `v1`, `stratified_group_split()` clustered texts using `jaccard_threshold = 0.85` over raw lowercase word tokens. Inspecting all `30` cross-split pairs (`0.80 <= J <= 0.833`) in `reports/phase2_audit_details.json` revealed three distinct causes:

1. **Abbreviation & Plural Variants Across Splits (`MaintNet`)**:
   - `#3 CYL ON R/H ENGINE HAS LOW COMPRESSION.` (`test`) vs `#3 CYL ON R/H ENG HAS LOW COMPRESSION.` (`train`, `J=0.800`)
   - `#2 & 4 INTAKE GASKETS LEAKING ON L/H ENGINE.` (`train`) vs `#2 & 4 INTAKE GASKET LEAKING ON L/H ENGINE.` (`test`, `J=0.800`)
   - `PERFORMED GROUND RUN, NO DEFECTS NOTED. OPS GOOD.` (`test`) vs `... OPS CK'ED GOOD.` (`train`, `J=0.800`)
2. **Word-Order Paraphrases & Left/Right Symmetry (`MaintIE` & `MaintNet`)**:
   - `unit replace cracked front quarter window` (`train`) vs `unit front window cracked replace` (`test`, `J=0.833`)
   - `unit repair bottom step bent cabin` (`val`) vs `unit repair bent cabin step` (`train`, `J=0.833`)
   - `FRONT R/H BAFFLE SIDE HAS A CRACK BY SCREW.` (`train`) vs `R/H BAFFLE FRONT SIDE HAS A CRACK.` (`test`, `J=0.800`)
3. **Maintenance Work-Order Templates (`MaintIE`)**:
   - `dragline unit N weekly service mechanical` (`test`) vs `unit - N weekly service mechanical` (`train`, `J=0.833`)
   - `unit replace leaking steering cylinder TBC` (`train`, labeled `Unknown` due to `TBC`) vs `unit - replace leaking steering cylinder` (`val`, labeled `Yes`, `J=0.833`) — **label inconsistency across splits!**

### Corrective Action (Justified for v2)
- Canonicalize industrial abbreviations (`eng -> engine`, `cyl -> cylinder`, `l/h -> left hand`, `r/h -> right hand`, `ck'ed -> checked`), normalize simple plurals, strip numeric/location slot markers (`#1..#4`, `left/right`), and lower the near-duplicate clustering threshold to **`Jaccard >= 0.72`**.
- Require `MaintIE_Silver` items containing both `TBC` and explicit defect terms (`leaking`, `cracked`, `broken`, `fault`) to be excluded from `Unknown` rather than conflicting with identical non-`TBC` records.

---

## 2. OpenFDA Recall Record Audit (`n = 326`)

Manual and rule-assisted auditing of all `326` `OpenFDA_Device_Recalls` rows in `v1` separated them into five distinct root-cause categories:

| Nature of Recall | Count | Share | Examples & Issue Found in v1 |
|---|---:|---:|---|
| **Manufacturing Defect** | **138** | 42.3% | Weld defects, chrome surface cracking, cassette seal leaks, graft delamination, sterility packaging breaches, lot concentration deviations. **Valid for manufacturing defect detection.** |
| **Unknown / Ambiguous** | **58** | 17.8% | `Under Investigation by firm` or `Other` field complaints (`"tingling sensation"`, `"invalid calibration curve"`). Should be `Unknown` or excluded rather than forced into defect categories. |
| **Regulatory / Documentation Issue** | **56** | 17.2% | Missing size on label (`MS_00023`), `45 cm` lead mislabeled as `52 cm` (`MS_00106`), missing EUA (`MS_00150`). In `v1`, size/length wording falsely triggered **`Dimensional Defects`**. |
| **Design Defect** | **38** | 11.7% | `Device Design` recalls (battery depletion, structural fatigue under clinical design loads) — design flaws, not manufacturing process/quality deviations. |
| **Software Defect** | **36** | 11.0% | Software/UI/firmware bugs (`Centricity Viewer`, `Spectral CT` slice thickness software bug, missing pre-shipment software load). **Not physical manufacturing defects.** |

### Corrective Action (Justified for v2)
1. **Exclude Software Defects (`36`) and Pure Design Defects (`38`)** from OpenFDA ingestion so the training/test distributions strictly reflect physical manufacturing, material, equipment, process, and compliance defects.
2. **Restrict Regulatory/Labeling Recalls** to `Quality and Compliance Deviations` only (preventing `"missing size/diameter on label"` from falsely triggering `Dimensional Defects`).
3. **Tag `Under Investigation` / Ambiguous OpenFDA records** with unconfirmed manufacturing root causes as `defect_present = "Unknown"`, `severity = "Unknown"`, `defect_labels = "None"` instead of guessing defect categories.

---

## 3. Verification After v2 Split Regeneration

| Check | Original (v1) | Improved (v2) |
|---|---:|---:|
| Total Unique Records | 2,017 | 1,939 |
| Train / Validation / Test | 1,406 / 302 / 309 | 1,349 / 296 / 294 |
| Exact Cross-Split Overlaps | 0 | 0 |
| Cross-Split Near-Duplicates (`J >= 0.80`) | **30** | **1** (`0` train↔test!) |
| OpenFDA Non-Mfg / Software / Labeling Hits | **36** | **10** (mostly genuine physical defects mentioning display/IFU) |
| Dimensional False Positives on Labeling Recalls | Present (`MS_00023`, `MS_00106`, `MS_00150`) | Resolved (mapped strictly to `Quality & Compliance`) |

Original `v1` splits remain untouched in `data/processed/v1_archive/`.

