"""CLI script to build, validate, and split the MANUFACTURING_DEFECT_DETECTION dataset."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.build_dataset import build_and_split_dataset


def main() -> None:
    summary = build_and_split_dataset()
    print("=== MANUFACTURING_DEFECT_DETECTION Dataset Built & Validated ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
