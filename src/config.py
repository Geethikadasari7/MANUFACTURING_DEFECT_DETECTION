"""Central configuration, taxonomy definitions, paths, and random seeds for MANUFACTURING_DEFECT_DETECTION."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ANNOTATIONS_DIR = DATA_DIR / "annotations"

MODELS_DIR = ROOT_DIR / "models"
BASELINES_DIR = MODELS_DIR / "baselines"
PROPOSED_MODEL_DIR = MODELS_DIR / "proposed"

EXPERIMENTS_DIR = ROOT_DIR / "experiments"
CONFIGS_DIR = EXPERIMENTS_DIR / "configurations"
RESULTS_DIR = EXPERIMENTS_DIR / "results"
PLOTS_DIR = EXPERIMENTS_DIR / "plots"

HISTORY_CSV_PATH = DATA_DIR / "inspection_history.csv"

RANDOM_SEED = 42
EVAL_SEEDS = [42, 123, 456]

DEFECT_CATEGORIES = [
    "Surface Defects",
    "Dimensional Defects",
    "Material Defects",
    "Machine and Equipment Failures",
    "Process Defects",
    "Quality and Compliance Deviations",
]

CATEGORY_SHORT_NAMES = {
    "Surface Defects": "Surface",
    "Dimensional Defects": "Dimensional",
    "Material Defects": "Material",
    "Machine and Equipment Failures": "Machine/Equip",
    "Process Defects": "Process",
    "Quality and Compliance Deviations": "Quality/Compliance",
}

SEVERITY_LABELS = ["Low", "Medium", "High"]
ALL_SEVERITY_LABELS = ["Low", "Medium", "High", "Unknown"]

DEFECT_PRESENT_VALUES = ["Yes", "No", "Unknown"]

DATASET_COLUMNS = [
    "sample_id",
    "text",
    "source_type",
    "product_type",
    "machine",
    "defect_labels",
    "defect_present",
    "severity",
    "evidence_text",
    "annotation_source",
]

DEFAULT_BACKBONE = "distilbert-base-uncased"
MAX_SEQ_LENGTH = 192
