# MANUFACTURING_DEFECT_DETECTION — Project Development & Implementation

**Problem Statement:** Deep Learning-Based Defect Detection in Manufacturing

I independently designed, developed, and integrated all components of this project, covering the complete workflow from dataset preparation to model training, evaluation, document processing, and application development.

| Component | Implementation | Key Responsibilities |
|---|---|---|
| Dataset Collection | `src/data/` | Industrial dataset collection, integration, and data management |
| Data Preprocessing | `src/preprocessing/` | Data cleaning, label preparation, duplicate handling, and dataset splitting |
| ML Baselines | `src/models/baselines.py` | TF-IDF, Logistic Regression, and Linear SVM |
| Deep Learning | `src/models/bilstm.py` | BiLSTM model implementation and training |
| Proposed Model | `src/models/manufacturesense_dl.py` | DistilBERT-based multi-label defect classification |
| Model Training | `scripts/` | Model training, experimentation, and checkpoint management |
| Model Evaluation | `src/evaluation/` | Performance comparison, multi-seed experiments, and external validation |
| Inference | `src/inference/` | Model prediction and defect classification |
| Document Processing | `src/document_processing/` | PDF, DOCX, TXT, and CSV text extraction |
| Reporting | `src/reporting/` | Prediction reports and evidence generation |
| Frontend | `app/` | Streamlit application and interactive dashboard |
| Testing | `tests/` | Unit testing and application verification |

**Development:** Independently developed and implemented all project components from end to end.
