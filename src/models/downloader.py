"""Download and extract pre-trained model weights from the GitHub Release asset."""

from __future__ import annotations

import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Tuple

from src.config import MODELS_DIR

MODEL_RELEASE_URL = (
    "https://github.com/Geethikadasari7/MANUFACTURING_DEFECT_DETECTION/"
    "releases/download/v1.0.0/MANUFACTURING_DEFECT_DETECTION_Models.zip"
)


def required_artifact_paths(models_dir: Path = MODELS_DIR) -> Tuple[Path, ...]:
    """Return the required model checkpoint paths inside models_dir."""
    d = Path(models_dir)
    return (
        d / "baselines" / "logistic_regression.joblib",
        d / "baselines" / "linear_svm.joblib",
        d / "baselines" / "bilstm" / "bilstm_weights.pt",
        d / "proposed" / "manufacturesense_dl" / "model_weights.pt",
    )


def models_ready(models_dir: Path = MODELS_DIR) -> bool:
    """Return True if all required pre-trained checkpoints exist locally."""
    return all(p.exists() for p in required_artifact_paths(models_dir))


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Safely extract zip contents into dest_dir, guarding against path traversal."""
    resolved_dest = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = (resolved_dest / member.filename).resolve()
            if not str(member_path).startswith(str(resolved_dest)):
                raise ValueError(f"Unsafe zip entry detected: {member.filename}")
        zf.extractall(resolved_dest)


def ensure_models_downloaded(
    models_dir: Path = MODELS_DIR,
    release_url: str = MODEL_RELEASE_URL,
    force: bool = False,
    timeout: int = 120,
) -> bool:
    """Download and extract pre-trained checkpoints if missing.

    Returns True when a download/extraction was performed, False if already present.
    """
    target_dir = Path(models_dir)
    if not force and models_ready(target_dir):
        return False

    target_dir.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        release_url,
        headers={"User-Agent": "MANUFACTURING_DEFECT_DETECTION-ModelDownloader/1.0"},
    )
    tmp_fd, tmp_name = tempfile.mkstemp(suffix=".zip", prefix="mdd_models_")
    tmp_path = Path(tmp_name)
    try:
        with open(tmp_fd, "wb") as out_f, urllib.request.urlopen(req, timeout=timeout) as resp:
            shutil.copyfileobj(resp, out_f, length=1024 * 1024)
        _safe_extract_zip(tmp_path, target_dir)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    if not models_ready(target_dir):
        missing = [str(p) for p in required_artifact_paths(target_dir) if not p.exists()]
        raise RuntimeError(f"Model archive extracted, but expected files are still missing: {missing}")

    return True
