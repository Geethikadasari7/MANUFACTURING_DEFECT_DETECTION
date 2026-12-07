"""Tests for the Starlette REST API, graceful error handling, and Streamlit UI search."""

from __future__ import annotations

from pathlib import Path

import pytest
from starlette.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api.server import app, get_cached_predictor
from src.config import PROPOSED_MODEL_DIR


def test_api_health_and_validation() -> None:
    client = TestClient(app)

    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert isinstance(body["available_models"], list)

    assert client.post("/predict", content=b"not-json").status_code == 400
    assert client.post("/predict", json={"text": "   "}).status_code == 400
    assert client.post("/predict", json={"text": "Scratch on plate", "model_key": "unknown"}).status_code == 400


def test_api_missing_checkpoint_returns_503(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.inference.predictor as pred_mod

    get_cached_predictor.cache_clear()
    monkeypatch.setattr(pred_mod, "PROPOSED_MODEL_DIR", tmp_path / "missing_models")

    client = TestClient(app)
    resp = client.post("/predict", json={"text": "Steel sheet has surface scratches."})
    assert resp.status_code == 503
    assert "not available" in resp.json()["error"].lower()
    get_cached_predictor.cache_clear()


def test_api_predict_end_to_end() -> None:
    if not (PROPOSED_MODEL_DIR / "manufacturesense_dl" / "model_weights.pt").exists():
        pytest.skip("MANUFACTURING_DEFECT_DETECTION checkpoint not available.")

    get_cached_predictor.cache_clear()
    client = TestClient(app)
    resp = client.post(
        "/predict",
        json={"text": "The rolled steel sheet shows visible scratches on the top surface."},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["defect_present"] == "Yes"
    assert "Surface Defects" in data["predicted_categories"]
    assert data["severity"] in {"Low", "Medium", "High"}


def test_ui_missing_checkpoint_graceful_error() -> None:
    code = """
from app.app_pages.analyze_text import render_analyze_text

def missing_predictor(model_key: str):
    raise FileNotFoundError(f"Missing {model_key}")

render_analyze_text(missing_predictor)
"""
    at = AppTest.from_string(code, default_timeout=30)
    at.run()
    at.text_area[0].set_value("Steel plate shows visible scratches.").run()
    at.button[0].click().run()
    assert not at.exception
    assert len(at.error) == 1
    assert "trained checkpoint" in at.error[0].value.lower()


def test_ui_inspection_history_search(tmp_path: Path) -> None:
    hist_csv = tmp_path / "hist.csv"
    hist_csv.write_text(
        "timestamp_utc,source_kind,source_ref,product_name,manufacturing_stage,machine,model_used,"
        "defect_present,finding_type,predicted_categories,severity,max_confidence,"
        "category_probabilities_json,evidence_summary,explanation,inference_ms\n"
        "2026-12-01 10:00:00 UTC,Direct Text,Scratch on steel,Steel plate,Final QC,Roller-01,DistilBERT,"
        "Yes,Explicitly Stated Defect,Surface Defects,High,0.9,{},Surface Defects: scratch,Detected scratch,15.0\n"
        "2026-12-01 10:05:00 UTC,Direct Text,No leaks noted,Pump,Maintenance,Press-04,DistilBERT,"
        "No,Normal Operation,Normal / None,Unknown,0.1,{},,No defect detected,10.0\n",
        encoding="utf-8",
    )
    code = f"""
import pathlib
import src.reporting.history as h
from app.app_pages import inspection_history as ih

h.HISTORY_CSV_PATH = pathlib.Path(r"{hist_csv}")
ih.load_history = lambda: h.load_history(pathlib.Path(r"{hist_csv}"))
ih.render_inspection_history()
"""
    at = AppTest.from_string(code, default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.dataframe[0].value) == 2

    at.text_input("history_search").set_value("Roller-01").run()
    assert not at.exception
    assert len(at.dataframe[0].value) == 1


def test_model_downloader_extracts_and_skips(tmp_path: Path) -> None:
    import zipfile
    from src.models.downloader import ensure_models_downloaded, models_ready, required_artifact_paths

    models_dir = tmp_path / "models"
    assert not models_ready(models_dir)

    archive_path = tmp_path / "test_models.zip"
    with zipfile.ZipFile(archive_path, "w") as zf:
        for req_path in required_artifact_paths(models_dir):
            zf.writestr(req_path.relative_to(models_dir).as_posix(), b"stub-weights")

    downloaded = ensure_models_downloaded(
        models_dir=models_dir,
        release_url=archive_path.as_uri(),
    )
    assert downloaded is True
    assert models_ready(models_dir)

    # Calling again when already present should skip download
    assert ensure_models_downloaded(models_dir=models_dir, release_url="https://invalid.example/unused.zip") is False

