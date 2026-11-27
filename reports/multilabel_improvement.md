# MANUFACTURING_DEFECT_DETECTION — Multi-Label Detection Improvement Report (Phase 4)

## 1. Root-Cause Investigation of Existing Weaknesses

Testing compound multi-defect sentences and cross-domain inputs on the baseline inference pipeline (`v1`) revealed three concrete bottlenecks:

1. **Sentence-Level Pooling Dilution**:
   - In `MANUFACTURING_DEFECT_DETECTION`, `[CLS] + mean_pooling` summarizes an entire section into one 768-d vector. When two distinct defects appear in one compound sentence (e.g., *"The machine overheated and produced components with dimensional deviations"*), the secondary defect's signal is diluted (`Machine = 0.1409`, `Dimensional = 0.5748`), leading to missed predictions.
2. **Validation Threshold Overfitting on Minority Classes**:
   - Unconstrained threshold search (`[0.20, 0.80]`) combined with `pos_weight` pushed thresholds on small validation subsets to `0.700` (`Dimensional`) and `0.800` (`Process`), causing `Process Defects` external recall to collapse to `0.000`.
3. **Multi-Sentence Negation Over-Triggering**:
   - In multi-sentence PDF pages containing both a defect sentence (*"The rolled steel plate contains several visible surface scratches."*) and a normal sentence (*"All dimensional gauges remained within tolerance."*), a page-level `"within tolerance"` negation check previously suppressed the active surface defect.

---

## 2. Principled Improvements Implemented (Zero Hardcoded Rules)

1. **Syntax-Aware Clause Segmentation (`split_compound_clauses` in `src/preprocessing/text_cleaner.py`)**:
   - Splits non-negated, non-contrastive compound reports into substantial clauses (`>= 3` words each) and runs batch inference on `[full_text] + clauses`, taking element-wise maximum probabilities from the **same trained neural model** (`clause_aware=True` in `ManufactureSensePredictor.analyze_section()`).
   - Sentences containing negation (`no`, `not`, `none`, `zero`), contrast (`but`, `however`, `whereas`), or historical/resolved/hypothetical markers are kept unsplit so contextual polarity is never broken.
2. **Regularized Validation Thresholds (`optimize_thresholds` in `src/evaluation/metrics.py`)**:
   - Constrained threshold selection to `[0.35, 0.65]` with a mild regularization penalty toward `0.50` (`obj = F1 - 0.025 * |t - 0.50|`).
3. **Sentence-Scoped Negation Verification (`assess_context_status` in `src/inference/evidence_extractor.py`)**:
   - Checks negation/historical cues sentence-by-sentence rather than letting a compliant sentence suppress an active defect in an adjacent sentence on the same page.

---

## 3. Before vs. After Comparison on Multi-Defect & Contextual Benchmark Cases

Measured on the trained `MANUFACTURING_DEFECT_DETECTION` checkpoint (`clause_aware=False` vs `clause_aware=True`):

| Input Text | Original (`clause_aware=False`) | Improved (`clause_aware=True`) |
|---|---|---|
| *"The steel plate has deep scratches and thickness exceeds the permitted tolerance."* | `['Dimensional Defects']` (`Surface=0.5539 < 0.575`) | **`['Surface Defects', 'Dimensional Defects']`** (`Surface=0.9180`, `Dim=0.8780`) |
| *"The casting contains cracks, surface porosity, and material contamination."* | `['Surface Defects', 'Material Defects']` | **`['Surface Defects', 'Material Defects']`** |
| *"The machine overheated and produced components with dimensional deviations."* | `Uncertain []` (`Machine=0.1409`, `Dim=0.5748`) | **`['Dimensional Defects', 'Machine and Equipment Failures']`** (`Machine=0.9379`, `Dim=0.8134`) |
| *"The product was inspected for cracks and none were found."* | `No []` | `No []` (negation preserved) |
| *"The previous batch had cracks, but the current batch passed inspection."* | `No []` | `No []` (historical contrast preserved) |
| *"The hydraulic seal leak reported yesterday on Press-04 was repaired and verified leak-free during morning startup checks."* | `No []` | `No []` (resolved issue preserved) |
| 10-page PDF with *"visible surface scratches"* + *"All dimensional gauges remained within tolerance"* | `No []` (bug: `"within tolerance"` suppressed page!) | **`Yes ['Surface Defects']`** (deduplicated across 10 pages) |
