"""Download pre-trained model weights from the GitHub v1.0.0 Release."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import MODELS_DIR
from src.models.downloader import MODEL_RELEASE_URL, ensure_models_downloaded, models_ready


def main() -> None:
    parser = argparse.ArgumentParser(description="Download pre-trained MANUFACTURING_DEFECT_DETECTION models.")
    parser.add_argument("--force", action="store_true", help="Re-download even if model files already exist.")
    parser.add_argument("--url", type=str, default=MODEL_RELEASE_URL, help="Override release zip URL.")
    args = parser.parse_args()

    if not args.force and models_ready(MODELS_DIR):
        print(f"All pre-trained models already exist in {MODELS_DIR}.")
        return

    print(f"Downloading pre-trained models from {args.url} ...")
    ensure_models_downloaded(models_dir=MODELS_DIR, release_url=args.url, force=args.force)
    print(f"Successfully downloaded and extracted pre-trained models into {MODELS_DIR}.")


if __name__ == "__main__":
    main()
