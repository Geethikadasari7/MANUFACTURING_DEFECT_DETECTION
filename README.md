
# MANUFACTURING_DEFECT_DETECTION

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/DistilBERT-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" />
  <img src="https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/NLP-8A2BE2?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" />
  <a href="https://github.com/Geethikadasari7/MANUFACTURING_DEFECT_DETECTION/actions/workflows/ci.yml"><img src="https://github.com/Geethikadasari7/MANUFACTURING_DEFECT_DETECTION/actions/workflows/ci.yml/badge.svg" /></a>
</p>

**Problem Statement:** Deep Learning-Based Defect Detection in Manufacturing

An individual capstone and placement project independently developed and maintained by me to detect and classify manufacturing defects from unstructured text reports and documents using Natural Language Processing (NLP) and Deep Learning.

---

## Why I Built This

In manufacturing plants, quality inspectors, suppliers, and maintenance technicians generate large amounts of textual information, including inspection logs, Non-Conformance Reports (NCRs), material test notes, and machine maintenance tickets.

Manually reviewing these documents takes time, while simple keyword-based searches often fail to understand the actual context.

For example:

- "The product has a crack." → Defect
- "The product was inspected for cracks and none were found." → Normal (Negation)
- "The previous batch had cracks, but the current batch passed." → Historical issue, current batch is fine
- "Batch on hold pending lab results." → Uncertain / Insufficient Information

I developed this system to run **locally on a normal laptop**, without requiring paid OpenAI or Gemini API keys. I also wanted to compare traditional Machine Learning approaches against a fine-tuned Transformer model (DistilBERT).

> **Note:** This tool classifies reported defects in text to help speed up document review. It does not physically inspect parts or replace a human QA engineer.

---

## Project Architecture

The project follows two major workflows: model development and document classification.

### Architecture Diagram

```mermaid
flowchart TB
    subgraph A["1. Dataset Collection and Preparation"]
        A1["MaintIE Dataset"]
        A2["Cleaned MaintNet"]
        A3["OpenFDA Device Recalls"]
        A4["Curated Edge Cases"]
        A1 --> B["Dataset Integration"]
        A2 --> B
        A3 --> B
        A4 --> B
        B --> C["Data Cleaning and Preprocessing"]
        C --> D["Train / Validation / Test Split"]
    end

    subgraph E["2. Model Training and Evaluation"]
        D --> E1["TF-IDF Features"]
        D --> E2["Tokenization"]
        E1 --> F1["Logistic Regression and Linear SVM"]
        E1 --> F2["BiLSTM"]
        E2 --> F3["DistilBERT Fine-Tuning"]
        F1 --> G["Model Evaluation"]
        F2 --> G
        F3 --> G
        G --> H["Saved Model Weights"]
    end

    subgraph I["3. Document Classification Application"]
        I1["User Uploads Document"]
        I1 --> I2["PDF / DOCX / TXT / CSV"]
        I2 --> I3["Text Extraction"]
        I3 --> I4["Text Cleaning and Preprocessing"]
        I4 --> I5["Trained DistilBERT Model"]
        H --> I5
        I5 --> I6["Multi-Label Defect Classification"]
        I6 --> I7["Defect Categories and Severity"]
        I7 --> I8["Evidence Highlighting and Results"]
        I8 --> I9["Streamlit Dashboard"]
    end
```

### Project Workflow

1. **Dataset Collection:** I collected industrial text data from MaintIE, Cleaned MaintNet, and OpenFDA Device Recalls, along with a small curated dataset for edge cases.
2. **Data Preprocessing:** Cleaned the text, handled duplicate records, and prepared training, validation, and testing datasets.
3. **Feature Extraction:** Used TF-IDF for traditional ML models and tokenization for deep learning models.
4. **Model Training:** Implemented Logistic Regression, Linear SVM, BiLSTM, and fine-tuned DistilBERT.
5. **Model Evaluation:** Compared models using Macro F1, Micro F1, Exact Match Accuracy, Hamming Loss, and inference latency.
6. **Document Processing:** Implemented extraction of text from PDF, DOCX, TXT, and CSV files.
7. **Defect Prediction:** Used the trained model to identify multiple defect categories from uploaded documents.
8. **Visualization:** Developed a Streamlit application to display predictions, evidence, and classification results.

---

## Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.11+ |
| Deep Learning | PyTorch |
| NLP and Transformers | Hugging Face Transformers, DistilBERT |
| Machine Learning | Scikit-learn |
| Text Processing | NLTK, TF-IDF |
| Data Processing | Pandas, NumPy, SciPy |
| Document Extraction | PyMuPDF, python-docx |
| OCR | Tesseract OCR |
| Frontend | Streamlit |
| Visualization | Plotly, Matplotlib |
| Testing | Pytest |

---

## Defect Categories Supported

The system supports **multi-label classification**, meaning one report can contain multiple defects simultaneously.

1. **Surface Defects:** Scratches, cracks, dents, pitting, and corrosion.
2. **Dimensional Defects:** Incorrect length, width, thickness, out-of-tolerance measurements, and misalignment.
3. **Material Defects:** Contamination, moisture, incorrect alloy/composition, and porosity.
4. **Machine and Equipment Failures:** Motor overheating, bearing failure, vibration, and oil/hydraulic leaks.
5. **Process Defects:** Incorrect temperature/pressure, improper curing, mixing ratio errors, and welding defects.
6. **Quality and Compliance Deviations:** Failed inspections, incorrect weight, and missing QA documents or labels.

Additional classification outcomes:

- **Normal / No Defect:** Includes negation, historical, resolved, and hypothetical cases.
- **Uncertain / Insufficient Information:** Used when the available text does not provide enough evidence for a reliable classification.

---

## Dataset and Models

I combined real public industrial datasets (approximately 96% of the dataset) with a small curated dataset (approximately 4%) to handle negation and edge cases.

### Datasets Used

- **MaintIE (MIT License):** Industrial maintenance work orders.
- **Cleaned MaintNet:** Mechanical and aviation maintenance logs, including "no defect/no leak" inspection sign-offs.
- **OpenFDA Device Recalls (Public Domain):** Manufacturing quality, process, and material recall texts.
- **External Validation Dataset:** 114 unseen records with zero synthetic records, sourced from CPSC 2023+ Recalls, NHTSA Vehicle Recalls, and held-out MaintNet normal checks.

### Dataset Preparation

After auditing the initial dataset split (`v1`), I cleaned OpenFDA software/design noise and corrected near-duplicate grouping.

The final dataset version (`v2`) contains **1,939 records**, split into 70/15/15:

| Dataset | Records |
|---|---:|
| Training | 1,349 |
| Validation | 296 |
| Testing | 294 |
| **Total** | **1,939** |

### Models Implemented

- TF-IDF + Logistic Regression
- TF-IDF + Linear SVM
- BiLSTM using PyTorch
- MANUFACTURING_DEFECT_DETECTION (Proposed fine-tuned DistilBERT)

---

## Results and Performance Evaluation

### Internal Test Set (v2, n = 294)

| Model | Macro F1 | Micro F1 | Exact Match Accuracy | Latency (ms/sample) |
|---|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | **0.7218** | 0.8297 | 0.8333 | 0.035 |
| TF-IDF + Linear SVM | 0.6300 | 0.8109 | 0.8265 | 0.076 |
| BiLSTM (PyTorch) | 0.6446 | 0.8035 | 0.8265 | 0.864 |
| **MANUFACTURING_DEFECT_DETECTION (DistilBERT, seed=42)** | 0.6785 | **0.8333** | **0.8503** | 29.198 |

### Multi-Seed Evaluation

For the proposed MANUFACTURING_DEFECT_DETECTION DistilBERT model, I conducted experiments using three random seeds (42, 123, and 456).

- **Macro F1:** 0.6676 ± 0.0112
- **Micro F1:** 0.8334 ± 0.0069
- **Severity Accuracy:** 0.9554 ± 0.0040

### External Validation (n = 114)

The models were evaluated on completely unseen external recall reports from CPSC, NHTSA, and held-out MaintNet records.

| Model | Macro F1 | Micro F1 | Hamming Loss |
|---|---:|---:|---:|
| Logistic Regression | 0.3508 | 0.3563 | 0.3012 |
| Linear SVM | 0.2857 | 0.3750 | 0.2193 |
| BiLSTM | 0.3950 | 0.4211 | 0.2734 |
| **MANUFACTURING_DEFECT_DETECTION** | **0.4407** | **0.5448** | **0.1857** |

### Key Findings

Although Logistic Regression performed well on familiar in-domain terminology, my DistilBERT model achieved better generalization on completely unseen external recall reports.

MANUFACTURING_DEFECT_DETECTION achieved the highest external Macro F1 and Micro F1, along with the lowest Hamming Loss among the evaluated models.

### Model Comparison

![Model Comparison](experiments/plots/model_comparison_metrics.png)

---

## Application Screenshots

| 1. Quality Inspection Dashboard | 2. Analyze Manufacturing Text | 3. Upload Manufacturing Documents (Single & Batch) |
|---|---|---|
| ![Dashboard](docs/screenshots/01_dashboard.jpg) | ![Analyze Text](docs/screenshots/02_analyze_text.jpg) | ![Upload Documents](docs/screenshots/03_upload_documents.png) |

| 4. Experimental Model Comparison & Ablation Study | 5. Searchable Inspection History | 6. Model Architecture & Technical Information |
|---|---|---|
| ![Model Comparison UI](docs/screenshots/04_model_comparison.jpg) | ![Inspection History](docs/screenshots/05_inspection_history.jpg) | ![Model Information](docs/screenshots/06_model_information.jpg) |

### 7. Automated Test Suite (27/27 Passed) & Application Launch
![Automated Tests and Launch](docs/screenshots/07_tests_and_launch.jpg)

---

## How to Run Locally

The trained model weights (`*.pt`, `*.joblib`) are excluded from Git using `.gitignore`.

After cloning the repository, follow these steps to set up the environment, prepare the datasets, train the models, and launch the application.

### 1. Clone the Repository (and Enter the Project Root)

```bash
git clone https://github.com/Geethikadasari7/MANUFACTURING_DEFECT_DETECTION.git
cd MANUFACTURING_DEFECT_DETECTION
```

> **Important:** Make sure your terminal is inside the folder containing `requirements.txt` and `run.py` before running the next steps (if you cloned inside an empty folder already named `MANUFACTURING_DEFECT_DETECTION`, open/cd into the inner `MANUFACTURING_DEFECT_DETECTION` folder). If you already cloned earlier, run `git pull origin main` to fetch the latest updates.

### 2. Create a Virtual Environment

> **Requirement:** Python **3.11 or newer** (`requires-python = ">=3.11"` in `pyproject.toml`).  
> On Windows, if your default `python` command points to Python 3.10 or older, explicitly invoke Python 3.11+ (e.g. `py -3.13` or the full path to Python 3.11+/3.13). Running `python -m venv .venv` with Python 3.10 over a Python 3.11/3.13 `.venv` causes C-extension import errors (`numpy._core._multiarray_umath` and `pymupdf` `_mupdf`).

```powershell
# Create .venv with Python 3.11+ (Windows py launcher / macOS / Linux)
py -3.13 -m venv .venv          # Windows (or py -3.11 -m venv .venv, or full python.exe path)
# python3.11 -m venv .venv      # macOS / Linux

# Activate the environment (Windows PowerShell):
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.venv\Scripts\Activate.ps1
# Windows (Command Prompt): .venv\Scripts\activate.bat
# macOS / Linux:            source .venv/bin/activate

# Verify Python is >= 3.11, then install dependencies
python --version
pip install -r requirements.txt
```

### 3. Download Pre-Trained Models (Required for All 27 Tests & Predictions)

Because the DistilBERT weights (`257 MB`) exceed GitHub's 100 MB commit limit, trained model weights are hosted in the [`v1.0.0` GitHub Release](https://github.com/Geethikadasari7/MANUFACTURING_DEFECT_DETECTION/releases/tag/v1.0.0). Download them in one command (`python run.py` also downloads them automatically if missing):

```bash
python scripts/download_models.py
```

### 4. Run All Tests (27/27) & Launch the Application

```bash
pytest -v
python run.py
```

> With the models downloaded in Step 3, `pytest -v` runs and passes **all 27/27 test cases (0 skipped)**, and `python run.py` launches the Streamlit web app (`http://localhost:8501`). *(Without Step 3, 14 non-model tests pass and 12 model tests are skipped until `python run.py` or `download_models.py` fetches the weights.)*

### 5. Optional: Launch the REST API

```bash
python api/server.py
```

Exposes `GET /health` and `POST /predict` on `http://127.0.0.1:8000` for real-time integration with external plant/QA systems.

### 6. Optional: Rebuild Dataset, Train & Evaluate from Scratch

Only needed if you want to regenerate datasets and retrain all 4 models locally (or via `notebooks/ManufactureSense_Colab_Training.ipynb` on Google Colab GPU):

```bash
python scripts/prepare_dataset.py
python scripts/train_baselines.py
python scripts/train_bilstm.py
python scripts/run_multiseed_proposed.py   # or python scripts/train_proposed_model.py for 1 seed
python scripts/evaluate_models.py
python scripts/evaluate_external.py --tag v2
python scripts/generate_comparison.py
```

---

## Key Features

- Multi-label manufacturing defect classification.
- DistilBERT-based deep learning model.
- Traditional ML and BiLSTM baseline comparisons.
- Detection of negation and historical defect references.
- Single and batch upload support for PDF, DOCX, TXT, and CSV documents.
- Optional OCR support for scanned PDFs.
- Evidence highlighting for document review.
- Local execution without paid LLM API keys.
- Interactive Streamlit dashboard with searchable inspection history.
- Lightweight REST API (`GET /health`, `POST /predict`) for real-time inference.
- Automated `pytest` suite and GitHub Actions CI workflow.
- Model evaluation using internal and external datasets.

---

## Known Limitations

- Classification labels are derived from existing tags and rule-based heuristics rather than manual factory QA validation.
- Scanned image-based PDFs require Tesseract OCR to be installed and configured.
- The system supports document-based defect classification and does not replace physical quality inspections.

---

## Future Enhancements

- Expand the industrial dataset with additional manufacturing inspection reports.
- Improve classification accuracy for rare defect categories.
- Enhance handling of complex negation and historical references.
- Add multilingual manufacturing document support.
- Explore deployment options for industrial quality management systems.

---

## Author

**Geethika Dasari**

Independently developed as a capstone and placement project. [GitHub Profile](https://github.com/Geethikadasari7)
