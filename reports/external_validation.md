# MANUFACTURING_DEFECT_DETECTION — Independent External Validation Report (Phase 3)

## 1. External Dataset Construction & Provenance

To test cross-domain generalization beyond the training sources (`MaintIE`, `Cleaned MaintNet`, `OpenFDA`, `Curated Calibration`), an independent evaluation dataset ([data/external/external_manufacturing_eval.csv](../data/external/external_manufacturing_eval.csv)) was constructed with **114** real-world records and **0 synthetic examples**:

| External Source | Records | License / Terms | Annotation Method |
|---|---:|---|---|
| **CPSC Product Safety Recalls (2023+)** (`saferproducts.gov`) | 69 | U.S. Public Domain (`17 U.S.C. § 105`) | Hazard description extraction + human-reviewed multi-label audit |
| **NHTSA Vehicle Mechanical Recalls** (`api.nhtsa.gov`) | 30 | U.S. Public Domain (`17 U.S.C. § 105`) | Recall summary extraction (non-software) + human-reviewed mapping |
| **Cleaned MaintNet Held-Out Normal** (`cleaned_maintnet.xlsx`) | 15 | Open academic research dataset | Unseen negative inspection sign-offs (`NO LEAKS`, `OPS CHECK GOOD`) |

### Strict Separation Guarantees
1. **Zero Training or Tuning**: Neither `v1` nor `v2` models touched this dataset during training, vocabulary fitting, hyperparameter selection, or threshold optimization.
2. **Zero Overlap**: Verified `0` exact normalized matches and canonical token overlap `Jaccard < 0.68` against all records in both `v1_archive` and `v2`.
3. **Class Distribution**: `Surface Defects (24)`, `Dimensional Defects (8)`, `Material Defects (24)`, `Machine and Equipment Failures (53)`, `Process Defects (25)`, `Quality and Compliance Deviations (22)`, `NO_DEFECT (15)`, and `55` multi-label records.

---

## 2. Quantitative External Results (Zero Tuning)

### A. Models Trained on `v1` Dataset (`n = 114`)

| Model | Macro P | Macro R | Macro F1 | Micro F1 | Weighted F1 | Exact Match Acc | Hamming Loss | Latency (ms/sample) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.3337 | 0.3814 | 0.2992 | 0.3280 | 0.2575 | 0.2018 | 0.3056 | 0.179 |
| Linear SVM | 0.3864 | 0.3459 | 0.2968 | 0.3241 | 0.2624 | 0.2193 | 0.2865 | 0.172 |
| BiLSTM | 0.3155 | 0.4173 | 0.3068 | 0.3471 | 0.2876 | 0.1491 | 0.3246 | 1.016 |
| **MANUFACTURING_DEFECT_DETECTION (v1)** | **0.6210** | **0.5018** | **0.4560** | **0.5358** | **0.4203** | **0.3333** | **0.1798** | 32.676 |

### B. Models Trained on De-Leaked `v2` Dataset + Regularized Thresholds (`n = 114`)

| Model | Macro P | Macro R | Macro F1 | Micro F1 | Weighted F1 | Exact Match Acc | Hamming Loss | Latency (ms/sample) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.5348 | 0.4326 | 0.3508 | 0.3563 | 0.3016 | 0.2193 | 0.3012 | 0.237 |
| Linear SVM | 0.5671 | 0.3024 | 0.2857 | 0.3750 | 0.2943 | 0.2105 | 0.2193 | 0.213 |
| BiLSTM | **0.6259** | 0.5055 | 0.3950 | 0.4211 | 0.3425 | 0.3246 | 0.2734 | 1.120 |
| **MANUFACTURING_DEFECT_DETECTION (v2)** | 0.5213 | **0.5139** | **0.4407** | **0.5448** | **0.4408** | **0.3509** | **0.1857** | 32.370 |

---

## 3. Per-Class External Performance (`v2` Models)

| Category (Support) | LR F1 (P / R) | Linear SVM F1 (P / R) | BiLSTM F1 (P / R) | MANUFACTURING_DEFECT_DETECTION F1 (P / R) |
|---|---|---|---|---|
| Surface Defects (`24`) | 0.769 (1.000 / 0.625) | 0.750 (0.938 / 0.625) | **0.810** (0.944 / 0.708) | 0.780 (0.657 / 0.958) |
| Dimensional Defects (`8`) | 0.250 (0.250 / 0.250) | 0.000 (0.000 / 0.000) | **0.308** (0.400 / 0.250) | 0.000 (0.000 / 0.000) |
| Material Defects (`24`) | 0.456 (0.394 / 0.542) | 0.074 (0.333 / 0.042) | 0.550 (0.393 / 0.917) | **0.868** (0.793 / 0.958) |
| Machine & Equipment (`53`) | 0.037 (1.000 / 0.019) | 0.197 (0.750 / 0.113) | 0.073 (1.000 / 0.038) | **0.222** (0.700 / 0.132) |
| Process Defects (`25`) | **0.216** (0.333 / 0.160) | 0.148 (1.000 / 0.080) | 0.207 (0.750 / 0.120) | 0.138 (0.500 / 0.080) |
| Quality & Compliance (`22`) | 0.376 (0.232 / 1.000) | 0.545 (0.382 / 0.955) | 0.423 (0.268 / 1.000) | **0.636** (0.477 / 0.955) |

---

## 4. Key Scientific Takeaways

1. **Pretrained Transformer Generalizes Far Better Out-of-Domain**: While sparse TF-IDF + Logistic Regression was competitive on in-domain `v2` test (`Macro F1 = 0.7218`), on unseen external data `MANUFACTURING_DEFECT_DETECTION` outperforms ALL baselines decisively on **Micro F1 (`0.5448` vs `0.3563–0.4211`)**, **Macro F1 (`0.4407` vs `0.2857–0.3950`)**, **Exact Match (`0.3509`)**, and **Hamming Loss (`0.1857`)**.
2. **Strengths**: `MANUFACTURING_DEFECT_DETECTION` transferred remarkably well to unseen `Material Defects` (`F1 = 0.868`, `R = 0.958`), `Surface Defects` (`F1 = 0.780`, `R = 0.958`), and `Quality & Compliance Deviations` (`F1 = 0.636`, `R = 0.955`).
3. **Domain-Shift Bottlenecks (Honest Limitations)**:
   - `Machine and Equipment Failures` (`R = 0.132`) and `Process Defects` (`R = 0.080`) dropped sharply on CPSC/NHTSA because CPSC/NHTSA describe consumer/vehicle failures (`"lithium-ion battery packs can overheat"`, `"handrails' welding can break"`, `"seat belt anchor point"`) rather than plant maintenance vocabulary (`"alternator"`, `"rocker cover"`, `"hydraulic hose"`).
   - `Dimensional Defects` (`n = 8` external, `n = 63` in `v2` train) scored `0.000` on `MANUFACTURING_DEFECT_DETECTION (v2)` because removing OpenFDA labeling noise left too few diverse dimensional training examples to bridge CPSC phrasing (`"shorter than minimum side height"`, `"thickness test"`).
