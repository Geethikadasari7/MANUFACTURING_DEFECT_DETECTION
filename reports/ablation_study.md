# MANUFACTURING_DEFECT_DETECTION — Ablation Study Report (Phase 6)

To isolate the contribution of each design component in the proposed **MANUFACTURING_DEFECT_DETECTION** DistilBERT model, all five configurations (`E1–E5`) were trained under identical controlled settings (`distilbert-base-uncased`, `seed=42`, `epochs=3`, `batch_size=32`, `max_seq_length=80`, `lr=3e-5`) on `train.csv` (`1,406` samples), tuned on `val.csv` (`302` samples), and evaluated on `test.csv` (`309` samples).

---

## 1. Controlled Ablation Results (`E1–E5`)

| Experiment | Configuration | Macro F1 | Micro F1 | Macro Recall | Hamming Loss | Inference (ms/sample) | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| **E1** | Base DistilBERT | 0.3963 | 0.7740 | 0.3683 | 0.0507 | 25.420 | 511.2 |
| **E2** | DistilBERT + Class Weighting | 0.6531 | 0.7907 | 0.7081 | 0.0583 | 25.036 | 494.6 |
| **E3** | DistilBERT + Domain Augmentation | 0.6223 | **0.7984** | 0.6329 | 0.0534 | 24.978 | 612.7 |
| **E4** | DistilBERT + Multi-Task Learning | 0.4238 | 0.6422 | 0.4434 | 0.0895 | 25.157 | 487.9 |
| **E5** | **Complete MANUFACTURING_DEFECT_DETECTION** | **0.6659** | 0.7846 | **0.7236** | 0.0604 | 24.952 | 609.0 |

*(Note: The main `MANUFACTURING_DEFECT_DETECTION` DistilBERT checkpoint in `reports/model_comparison.md` achieved `Macro F1 = 0.7694` and `Micro F1 = 0.8802` under a separate, higher-budget training protocol: `epochs=4`, `batch_size=16`, `max_seq_length=96`, yielding `444` optimizer steps vs. `168` steps in the `3`-epoch `batch_size=32`, `max_seq_length=80` ablation protocol. Because `E5` had 62% fewer gradient updates and stopped at `val_macro_f1 = 0.6184` vs `0.7212` for the 4-epoch main run, the two protocols are reported separately and must not be merged.)*

---

## 1.5 Protocol Comparison: Main Run vs. E5 Ablation

| Protocol Dimension | Main `MANUFACTURING_DEFECT_DETECTION` | Ablation `E5` | Impact |
|---|---|---|---|
| Epochs | 4 | 3 | Extra epoch raised `val_macro_f1` from `0.6783` → `0.7212` |
| Batch Size | 16 (111 steps/epoch) | 32 (56 steps/epoch) | ~2× more gradient steps per epoch |
| Total Optimizer Steps | **444** | **168** | 2.64× more parameter updates |
| Max Sequence Length | 96 tokens | 80 tokens | Less truncation on longer recall texts |
| Validation Thresholds | `[0.575, 0.700, 0.625, 0.650, 0.800, 0.750]` | `[0.500, 0.650, 0.550, 0.525, 0.600, 0.675]` | Better calibrated precision-recall balance at convergence |
| Test Macro F1 / Micro F1 | **0.7694 / 0.8802** | **0.6659 / 0.7846** | Directly explained by training budget & convergence |

---

## 2. Empirical Conclusions

1. **Class Weighting (`pos_weight`) is essential (`E2` vs `E1`)**:
   - Improves Macro F1 by **+0.2568** (`0.3963 → 0.6531`) and Macro Recall by **+0.3398** (`0.3683 → 0.7081`).
   - Base DistilBERT with unweighted BCE severely neglects rarer classes (`Dimensional`, `Material`, `Process`), collapsing Macro F1 despite decent Micro F1.
2. **Domain-Specific Augmentation helps generalization (`E3` vs `E1`)**:
   - Improves Macro F1 by **+0.2260** (`0.3963 → 0.6223`) and reaches the highest 3-epoch Micro F1 (**`0.7984`**), showing that synonym/paraphrase variations on defective and contextual normal training examples reduce overfitting.
3. **Multi-Task Severity Supervision alone requires class weighting (`E4` vs `E1`)**:
   - Without defect class weighting, adding the auxiliary severity head (`loss_weight=0.35`) lowered 3-epoch Micro F1 (`0.7740 → 0.6422`) because severity gradients competed with unweighted minority defect categories under a limited 3-epoch budget.
4. **Combined Pipeline (`E5`) maximizes Macro F1 & Macro Recall**:
   - Combining class weighting + domain augmentation + multi-task severity + validation threshold optimization achieves the highest 3-epoch **Macro F1 (`0.6659`)** and **Macro Recall (`0.7236`)**, while additionally providing `Low/Medium/High` severity predictions without increasing inference latency (`24.95 ms/sample`) or model size.
