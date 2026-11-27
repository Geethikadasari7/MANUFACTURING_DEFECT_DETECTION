"""Dataset schema, validation, and leakage-resistant splitting."""

from src.data.schema import (
    decode_defect_labels,
    encode_defect_labels,
    normalize_for_dedup,
    validate_dataset,
)
from src.data.split_dataset import stratified_group_split

__all__ = [
    "decode_defect_labels",
    "encode_defect_labels",
    "normalize_for_dedup",
    "validate_dataset",
    "stratified_group_split",
]
