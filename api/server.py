"""Lightweight REST API for real-time manufacturing defect detection inference.

Run locally with:
    python api/server.py
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import BASELINES_DIR, PROPOSED_MODEL_DIR
from src.inference.predictor import ManufactureSensePredictor

VALID_MODEL_KEYS = ("manufacturesense_dl", "logistic_regression", "linear_svm", "bilstm")


def available_model_keys() -> list[str]:
    """Return model keys whose trained checkpoints currently exist on disk."""
    checks = {
        "manufacturesense_dl": PROPOSED_MODEL_DIR / "manufacturesense_dl" / "model_weights.pt",
        "logistic_regression": BASELINES_DIR / "logistic_regression.joblib",
        "linear_svm": BASELINES_DIR / "linear_svm.joblib",
        "bilstm": BASELINES_DIR / "bilstm" / "bilstm_weights.pt",
    }
    return [k for k, path in checks.items() if path.exists()]


@lru_cache(maxsize=4)
def get_cached_predictor(model_key: str) -> ManufactureSensePredictor:
    """Cache loaded predictor instances by model_key."""
    return ManufactureSensePredictor(model_key=model_key)


async def health(request: Request) -> JSONResponse:
    """Return service health and currently available trained models."""
    avail = available_model_keys()
    return JSONResponse(
        {
            "status": "ok",
            "available_models": avail,
            "default_model_ready": "manufacturesense_dl" in avail,
        }
    )


async def predict(request: Request) -> JSONResponse:
    """Analyze manufacturing text and return structured multi-label defect predictions."""
    try:
        payload: Dict[str, Any] = await request.json()
    except Exception:
        return JSONResponse({"error": "Request body must be valid JSON."}, status_code=400)

    if not isinstance(payload, dict):
        return JSONResponse({"error": "JSON body must be an object."}, status_code=400)

    text = str(payload.get("text", "")).strip()
    if not text:
        return JSONResponse({"error": "Field 'text' must be a non-empty string."}, status_code=400)

    model_key = str(payload.get("model_key", "manufacturesense_dl")).strip()
    if model_key not in VALID_MODEL_KEYS:
        return JSONResponse(
            {"error": f"Unsupported model_key '{model_key}'. Choose from {list(VALID_MODEL_KEYS)}."},
            status_code=400,
        )

    try:
        predictor = get_cached_predictor(model_key)
    except FileNotFoundError:
        return JSONResponse(
            {"error": f"Model checkpoint for '{model_key}' is not available on disk."},
            status_code=503,
        )

    result = predictor.analyze_document(text)
    return JSONResponse(
        {
            "model_name": result.model_name,
            "defect_present": result.defect_present,
            "finding_type": result.finding_type,
            "predicted_categories": result.predicted_categories,
            "category_probabilities": result.category_probabilities,
            "severity": result.severity,
            "evidence": result.evidence,
            "explanation": result.explanation,
            "total_inference_ms": result.total_inference_ms,
            "sections": [
                {
                    "section_index": s.section_index,
                    "text": s.text,
                    "defect_present": s.defect_present,
                    "finding_type": s.finding_type,
                    "predicted_categories": s.predicted_categories,
                    "severity": s.severity,
                    "inference_ms": s.inference_ms,
                }
                for s in result.section_results
            ],
        }
    )


app = Starlette(
    routes=[
        Route("/health", health, methods=["GET"]),
        Route("/predict", predict, methods=["POST"]),
    ]
)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
