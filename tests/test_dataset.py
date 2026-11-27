"""Automated tests for dataset integrity, schema validation, and split isolation."""

import pandas as pd
import pytest

from src.config import PROCESSED_DATA_DIR
from src.data.schema import encode_defect_labels, normalize_for_dedup, validate_dataset


def test_full_dataset_valid() -> None:
    df = pd.read_csv(PROCESSED_DATA_DIR / "manufacturing_defects.csv")
    audit = validate_dataset(df)
    assert audit["total_samples"] >= 1000
    assert audit["multi_label_count"] > 0
    for cat, count in audit["category_counts"].items():
        assert count > 0, f"Category '{cat}' has zero samples"


def test_splits_exist_and_no_leakage() -> None:
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DATA_DIR / "val.csv")
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test.csv")

    assert len(train_df) > len(val_df)
    assert len(val_df) > 0 and len(test_df) > 0

    train_norm = set(train_df["text"].map(normalize_for_dedup))
    val_norm = set(val_df["text"].map(normalize_for_dedup))
    test_norm = set(test_df["text"].map(normalize_for_dedup))

    assert len(train_norm & val_norm) == 0
    assert len(train_norm & test_norm) == 0
    assert len(val_norm & test_norm) == 0


def test_schema_rejects_invalid_rows() -> None:
    df = pd.read_csv(PROCESSED_DATA_DIR / "test.csv").head(5).copy()

    # Empty text
    bad_empty = df.copy()
    bad_empty.loc[0, "text"] = "   "
    with pytest.raises(ValueError):
        validate_dataset(bad_empty)

    # Duplicate normalized text
    bad_dup = df.copy()
    bad_dup.loc[1, "text"] = bad_dup.loc[0, "text"]
    with pytest.raises(ValueError):
        validate_dataset(bad_dup)

    # Invalid label mapping
    with pytest.raises(ValueError):
        encode_defect_labels("NonExistent Defect Category")
