"""Convenience launcher for MANUFACTURING_DEFECT_DETECTION Streamlit application."""

import subprocess
import sys
from pathlib import Path

from src.models.downloader import ensure_models_downloaded, models_ready


def main() -> None:
    if not models_ready():
        print("Pre-trained model weights not found locally. Downloading from GitHub Release v1.0.0...")
        try:
            ensure_models_downloaded()
            print("Model download complete.")
        except Exception as exc:
            print(f"Warning: Automatic model download failed ({exc}). Launching UI anyway.")

    app_path = Path(__file__).resolve().parent / "app" / "main.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)], check=True)


if __name__ == "__main__":
    main()
