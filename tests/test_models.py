"""Automated tests for trained model loading, tokenization, predictions, negation, and uncertainty."""

import pytest

from src.config import BASELINES_DIR, DEFECT_CATEGORIES, PROPOSED_MODEL_DIR
from src.inference.predictor import ManufactureSensePredictor


@pytest.fixture(scope="module")
def proposed_predictor() -> ManufactureSensePredictor:
    if not (PROPOSED_MODEL_DIR / "manufacturesense_dl" / "model_weights.pt").exists():
        pytest.skip("MANUFACTURING_DEFECT_DETECTION has not been trained yet.")
    return ManufactureSensePredictor(model_key="manufacturesense_dl")


def test_all_models_load_and_predict() -> None:
    sample = "Hydraulic hose is leaking fluid near the main press cylinder."
    for key, artifact in [
        ("logistic_regression", BASELINES_DIR / "logistic_regression.joblib"),
        ("linear_svm", BASELINES_DIR / "linear_svm.joblib"),
        ("bilstm", BASELINES_DIR / "bilstm" / "bilstm_weights.pt"),
        ("manufacturesense_dl", PROPOSED_MODEL_DIR / "manufacturesense_dl" / "model_weights.pt"),
    ]:
        if not artifact.exists():
            pytest.skip(f"Model artifact missing: {artifact}")
        pred = ManufactureSensePredictor(model_key=key)
        res = pred.analyze_section(sample)
        assert res.defect_present in {"Yes", "No", "Uncertain"}
        assert len(res.category_probabilities) == len(DEFECT_CATEGORIES)


def test_single_label_predictions(proposed_predictor: ManufactureSensePredictor) -> None:
    res_surface = proposed_predictor.analyze_section(
        "The steel sheet contains several visible scratches along its surface. The finishing quality is below standard."
    )
    assert res_surface.defect_present == "Yes"
    assert "Surface Defects" in res_surface.predicted_categories
    assert len(res_surface.evidence) >= 1

    res_proc = proposed_predictor.analyze_section(
        "The heating temperature reached 280°C, exceeding the specified operating limit of 220°C."
    )
    assert res_proc.defect_present == "Yes"
    assert "Process Defects" in res_proc.predicted_categories


def test_multi_label_prediction(proposed_predictor: ManufactureSensePredictor) -> None:
    res = proposed_predictor.analyze_section(
        "LWR BOLT FOR OIL COOLER FLANGE LOOSE, CRACKED AND LEAKING OIL."
    )
    assert res.defect_present == "Yes"
    assert "Surface Defects" in res.predicted_categories
    assert "Machine and Equipment Failures" in res.predicted_categories

    doc_res = proposed_predictor.analyze_document(
        "The steel plate has visible surface cracks.\n\n"
        "The heating temperature reached 280°C, exceeding the specified operating limit of 220°C."
    )
    assert doc_res.defect_present == "Yes"
    assert "Surface Defects" in doc_res.predicted_categories
    assert "Process Defects" in doc_res.predicted_categories


def test_normal_and_negation_reports(proposed_predictor: ManufactureSensePredictor) -> None:
    res_norm = proposed_predictor.analyze_section(
        "The manufactured components passed dimensional inspection and complied with the required material specifications."
    )
    assert res_norm.defect_present == "No"
    assert res_norm.predicted_categories == []

    res_neg = proposed_predictor.analyze_section(
        "The product was inspected for cracks and none were found."
    )
    assert res_neg.defect_present == "No"
    assert res_neg.predicted_categories == []


def test_historical_and_unknown_inputs(proposed_predictor: ManufactureSensePredictor) -> None:
    res_hist = proposed_predictor.analyze_section(
        "The previous batch had cracks, but the current batch passed inspection."
    )
    assert res_hist.defect_present == "No"

    res_resolved = proposed_predictor.analyze_section(
        "The hydraulic seal leak reported yesterday on Press-04 was repaired and verified leak-free during morning startup checks."
    )
    assert res_resolved.defect_present == "No"

    res_hyp = proposed_predictor.analyze_section(
        "SOP note: If oven temperature exceeds 230°C, thermal scorching could occur; current run remained stable at 195°C."
    )
    assert res_hyp.defect_present == "No"

    res_unk = proposed_predictor.analyze_section(
        "Batch B-409 placed on hold pending metallurgical lab results; insufficient information to confirm."
    )
    assert res_unk.defect_present == "Uncertain"
    assert res_unk.severity == "Unknown"


def test_severity_and_verbatim_evidence(proposed_predictor: ManufactureSensePredictor) -> None:
    text = "The raw material received from the supplier contains excessive moisture and foreign particles, making it unsuitable for production."
    res = proposed_predictor.analyze_section(text)
    assert res.defect_present == "Yes"
    assert res.severity in {"Low", "Medium", "High"}
    assert len(res.severity_probabilities) == 3
    assert len(res.evidence) >= 1
    for ev in res.evidence:
        assert ev["span"].lower() in text.lower()
