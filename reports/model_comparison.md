# MANUFACTURING_DEFECT_DETECTION — Experimental Model Comparison (v1 Original vs. v2 De-Leaked & 3-Seed Reproducibility)

All models were trained strictly on `train.csv`, tuned/thresholded exclusively on `val.csv`, and evaluated once on the untouched `test.csv`.

---

## 1. Improved De-Leaked Dataset (`v2`, `n = 294` Test Samples)

After Phase 2 removed `30` cross-split near-duplicate pairs (`J >= 0.80` reduced to `1`, `0` train↔test pairs) and filtered OpenFDA software/design/labeling noise:

| Model | Macro Precision | Macro Recall | Macro F1 | Micro F1 | Weighted F1 | Exact Match Acc | Hamming Loss | Latency (ms/sample) | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | 0.7191 | **0.7481** | **0.7218** | 0.8297 | **0.8420** | 0.8333 | 0.0442 | 0.035 | 0.198 |
| **Linear SVM** | **0.7605** | 0.5800 | 0.6300 | 0.8109 | 0.7958 | 0.8265 | 0.0471 | 0.076 | 0.419 |
| **BiLSTM** | 0.6449 | 0.6589 | 0.6446 | 0.8035 | 0.8037 | 0.8265 | 0.0516 | 0.864 | 3.392 |
| **MANUFACTURING_DEFECT_DETECTION (seed=42)** | 0.6822 | 0.6824 | 0.6785 | **0.8333** | 0.8364 | **0.8503** | **0.0431** | 29.198 | 258.410 |

### 3-Seed Reproducibility for `MANUFACTURING_DEFECT_DETECTION` (`v2`, Seeds `42, 123, 456`)

| Metric | Mean ± Std |
|---|---:|
| **Macro F1** | `0.6676 ± 0.0112` |
| **Micro F1** | `0.8334 ± 0.0069` |
| **Weighted F1** | `0.8300 ± 0.0049` |
| **Severity Accuracy** | `0.9554 ± 0.0040` |
| **Training Duration (CPU)** | `1002.1 ± s` (~16.7 min/seed) |
| **Inference Latency** | `31.83 ms/sample` |
| **Model Size** | `258.41 MB` |

**Per-Class 3-Seed F1 (`v2`):**
- Surface Defects: `0.951 ± 0.010`
- Machine & Equipment Failures: `0.959 ± 0.008`
- Quality & Compliance Deviations: `0.604 ± 0.011`
- Process Defects: `0.562 ± 0.076`
- Material Defects: `0.485 ± 0.010`
- Dimensional Defects: `0.445 ± 0.008`

---

## 2. Original Dataset Baseline Comparison (`v1_archive`, `n = 309` Test Samples)

*(Preserved immutably in `experiments/results/v1_archive/` for transparent comparison before de-leaking and OpenFDA noise removal.)*

| Model | Macro Precision | Macro Recall | Macro F1 | Micro F1 | Weighted F1 | Exact Match Acc | Hamming Loss | Latency (ms/sample) | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression (`v1`) | 0.7251 | 0.7843 | 0.7470 | 0.8481 | 0.8526 | 0.8317 | 0.0415 | 0.030 | 0.215 |
| Linear SVM (`v1`) | 0.7448 | **0.7863** | 0.7561 | 0.8605 | 0.8633 | 0.8382 | 0.0383 | 0.070 | 0.456 |
| BiLSTM (`v1`) | 0.6589 | 0.7737 | 0.6949 | 0.8337 | 0.8421 | 0.8285 | 0.0469 | 0.904 | 3.479 |
| **MANUFACTURING_DEFECT_DETECTION (`v1`)** | **0.8439** | 0.7388 | **0.7694** | **0.8802** | **0.8711** | **0.8641** | **0.0313** | 39.132 | 258.410 |

---

## 3. Honest Interpretation (Internal vs. External)

1. **Impact of De-Leaking (`v1 -> v2`)**: Removing `30` near-duplicate template pairs across splits and noisy OpenFDA recalls caused all models' in-domain scores to drop (`Linear SVM` Macro F1 `-12.6 pp`, `MANUFACTURING_DEFECT_DETECTION` Macro F1 `-9.1 pp`), confirming that `v1` inflated sparse n-gram baselines via near-duplicate maintenance templates.
2. **In-Domain (`v2`) Trade-Off**: On `v2` internal test data, `MANUFACTURING_DEFECT_DETECTION` achieves the highest **Micro F1 (`0.8333`)**, **Exact Match Accuracy (`0.8503`)**, and lowest **Hamming Loss (`0.0431`)**, while **TF-IDF + Logistic Regression** edges ahead on **Macro F1 (`0.7218` vs `0.6785`)** due to stronger precision/recall on the smallest in-domain classes (`Dimensional`, `n=13`, `Process`, `n=17`).
3. **Out-of-Domain External Validation (`n = 114`, CPSC + NHTSA)**: On completely unseen external domains (`reports/external_validation.md`), `MANUFACTURING_DEFECT_DETECTION` decisively outperforms all baselines (`Macro F1 = 0.4407`, `Micro F1 = 0.5448` vs `LR = 0.3508 / 0.3563`, `SVM = 0.2857 / 0.3750`, `BiLSTM = 0.3950 / 0.4211`).
