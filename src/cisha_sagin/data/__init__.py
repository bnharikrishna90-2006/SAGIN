"""Telemetry schema validation, scaling, leakage-free splitting, and synthetic demo data."""

from __future__ import annotations

from cisha_sagin.data.preprocessing import (
    DEFAULT_FEATURES,
    MinMaxScalerCustom,
    RobustScalerCustom,
    ValidationReport,
    split_by_group,
    validate_and_clean_telemetry,
)
from cisha_sagin.data.synthetic import generate_synthetic_sagin_dataset

__all__ = [
    "DEFAULT_FEATURES",
    "MinMaxScalerCustom",
    "RobustScalerCustom",
    "ValidationReport",
    "generate_synthetic_sagin_dataset",
    "split_by_group",
    "validate_and_clean_telemetry",
]
