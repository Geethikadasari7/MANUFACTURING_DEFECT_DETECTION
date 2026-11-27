# MANUFACTURING_DEFECT_DETECTION — Error Analysis Report (Phase 8)

**Evaluated Model:** `MANUFACTURING_DEFECT_DETECTION` (DistilBERT) on the held-out test set (`n = 309`)  
**Exact Multi-Label Matches:** `267 / 309` (`86.41%`)  
**Samples with >= 1 False Negative:** `31` | **Samples with >= 1 False Positive:** `24`

---

## 1. Major Error Categories Observed on Test Data

### A. Contrastive Historical & Hypothetical Context (False Positives)
- `MS_01133`: *"Last week's supplier shipment showed excessive moisture, whereas today's delivery tested dry and compliant with material specs."*  
  - **Raw Model Output:** `Material Defects` (`0.643`), `Quality & Compliance` (`0.740`).  
  - **Cause:** Positive defect phrasing in the historical first clause dominated pooled token representations despite `"whereas today's delivery tested dry"`.
- `MS_01159`: *"Training guideline: Improper mixing ratios would cause inadequate curing; automated dispenser verified nominal 1:1 ratio all shift."*  
  - **Raw Model Output:** `Quality & Compliance` (`0.754`).  
  - **Cause:** Hypothetical/SOP phrasing (`"Training guideline"`, `"would cause"`) triggered defect heads due to scarcity of hypothetical negative training pairs.
- **Mitigation Verified in Phase 3:** Updated `assess_context_status()` in `src/inference/evidence_extractor.py` to handle explicit non-contrastive negation (`"none were found"`), hypothetical indicators (`"would cause"`, `"training guideline"`), and historical resolution indicators.

### B. Class Boundary Overlap (`Process` vs `Machine`, `Material` vs `Surface`)
- `MS_00241`: *"unit repair low rear brake pressure fault"* — True: `Process Defects`, Pred: `Machine and Equipment Failures` (`0.941`; `Process` was `0.602` vs threshold `0.800`).
- `MS_00735`: *"unit - high exhaust temperature"* — True: `Process Defects`, Pred: `Machine and Equipment Failures` (`0.752`; `Process` was `0.739` vs threshold `0.800`).
- `MS_00033`: *"Glass-fiber reinforcement mat contains stray metallic filings and discolored binder spots along the outer wrap."* — True: `Material Defects`, Pred: `Surface Defects` (`0.966`) because `"discolored"` strongly correlates with `Surface Defects`.
- **Insight:** Many `Process Defects` misses (`R = 0.444`) occurred when the model actually scored `0.60–0.74` for `Process Defects`, but the aggressive validation threshold (`0.800`) suppressed the prediction.

### C. OpenFDA Ground-Truth Noise
- `MS_01317`: *"The carton label may not reflect the correct size of the acetabular cup."*  
  - Ground truth from OpenFDA `root_cause_description` was `Process Defects`, while `MANUFACTURING_DEFECT_DETECTION` predicted `Dimensional Defects (0.723); Quality and Compliance Deviations (0.925)`. Semantically, the model's prediction is arguably more accurate than the noisy OpenFDA root-cause mapping.
- `MS_00363`: *"Final software load did not occur prior to shipment of select programmers."* — Software/shipment recall (`0.690` vs `0.750` threshold) missed because software deployment is outside physical manufacturing defects.

### D. Borderline Rare-Keyword Sensitivity
- In unit testing, `"The steel plate contains multiple deep scratches and its thickness exceeds the specified tolerance by 0.4 mm."` produced `Dimensional Defects = 0.9036` and `Surface Defects = 0.4952` (just under its `0.575` threshold) because `"scratches"` occurs far less often than `"cracks"` in MaintIE/MaintNet.

---

## 2. Text-Based Detection vs. Physical Verification

MANUFACTURING_DEFECT_DETECTION (proposed DistilBERT and comparison baselines) classifies **reported defect descriptions in text**, not physical products directly:
1. A report claiming `"no cracks found"` can only verify what the inspector recorded; uninspected or unreported physical flaws cannot be detected from text alone.
2. High model confidence indicates linguistic similarity to documented defect patterns, **not** physical severity or root-cause proof.
3. All `Uncertain` or `High`-severity alerts should undergo physical re-inspection or engineering disposition before scrap/release decisions.
