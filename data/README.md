# MANUFACTURING_DEFECT_DETECTION — Dataset Documentation

**Problem Statement:** Deep Learning-Based Defect Detection in Manufacturing

## Overview

The MANUFACTURING_DEFECT_DETECTION dataset (`data/processed/manufacturing_defects.csv`) combines real-world industrial maintenance work orders, mechanical logbooks, public-domain product quality recalls, and a small expert-curated calibration set for contextual edge cases (multi-label defects, negation, historical/resolved/hypothetical references, and insufficient/unknown findings).

## Sources and Licensing

| Source | Description | License / Terms |
|---|---|---|
| **MaintIE** (`nlp-tlp/maintie`) | Expert-annotated gold (`gold_release.json`) and coarse-annotated silver (`silver_release.json`) industrial maintenance work orders (LREC-COLING 2024). | MIT License |
| **Cleaned MaintNet** (`nadine-amin/Cleaned-MaintNet-Aviation-Maintenance-Dataset`, Akhbardeh et al., COLING 2020) | Cleaned mechanical/aviation maintenance logbook problem & inspection action records, including negative inspection findings (`NO LEAKS NOTED`, `NO DEFECTS NOTED`, `INDICATED NORMAL`). | Open academic research resource |
| **OpenFDA Device Recalls** (`api.fda.gov/device/recall.json`) | U.S. FDA Medical Device Enforcement / Recall reports covering manufacturing process control, material contamination, dimensional deviations, sterility failures, and labeling compliance. | U.S. Public Domain |
| **Curated Domain Calibration** (`data/annotations/curated_manufacturing_reports.json`) | Expert-authored manufacturing quality, material spec, process log, and contextual edge-case examples (negation, historical, resolved, hypothetical, unknown). | MIT License (this repo) |

## Taxonomy (Multi-Label)

1. `Surface Defects` (scratches, cracks, dents, pitting, corrosion, chafing, poor finishing)
2. `Dimensional Defects` (length/width/thickness deviations, out-of-tolerance, misalignment, warpage, ovality)
3. `Material Defects` (contamination, impurities, excessive moisture, wrong alloy/composition, porosity, brittleness)
4. `Machine and Equipment Failures` (motor overheating, bearing failure, vibration, mechanical wear, hydraulic/seal leaks, unserviceable assemblies)
5. `Process Defects` (temperature/pressure deviations, inadequate curing, incorrect mixing ratios, weld/sealing process errors)
6. `Quality and Compliance Deviations` (failed inspection, out-of-spec weight, non-conformance, sterility/compliance/labeling/documentation failures)

## Annotation & Splitting Policy

- Exact normalized-text deduplication is enforced prior to splitting.
- `stratified_group_split()` clusters near-duplicate texts (Jaccard >= 0.85) and shared `group_id`s before performing multi-label stratified splitting (`70% Train / 15% Validation / 15% Test`).
- `test.csv` is held out strictly untouched during model selection, hyperparameter tuning, and threshold optimization.
- Severity (`Low`, `Medium`, `High`, `Unknown`) is masked (`-100`) on non-defective or unknown samples during multi-task training so the severity head learns only from reliable defective labels.

## Regeneration

```bash
python scripts/prepare_dataset.py
```
