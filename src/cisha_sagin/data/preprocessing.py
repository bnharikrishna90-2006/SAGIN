"""Telemetry preprocessing and leakage-free splitting (Section V-A, Eq. 8-9, R1 & R10)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


DEFAULT_FEATURES: List[str] = [
    "packetcount",
    "latency",
    "throughput",
    "packetlossrate",
    "hopcount",
    "rssi",
    "battery",
]

IDENTIFIER_COLUMNS = {"source", "target", "scenario_id", "run_id", "episode_id", "timestamp", "attack_family"}

# Explicit domain validity ranges for Requirement R1
NUMERIC_BOUNDS: Dict[str, Tuple[float, float]] = {
    "packetcount": (0.0, 1e9),
    "latency": (0.0, 60_000.0),
    "throughput": (0.0, 1e9),
    "packetlossrate": (0.0, 1.0),
    "hopcount": (0.0, 64.0),
    "rssi": (-140.0, 20.0),
    "battery": (0.0, 100.0),
}


@dataclass
class ValidationReport:
    """Audit trail of malformed/invalid telemetry rows handled explicitly (R1)."""

    input_rows: int
    output_rows: int
    dropped_missing_required: int = 0
    dropped_non_finite: int = 0
    dropped_out_of_range: int = 0
    dropped_invalid_labels: int = 0
    missing_columns: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


def validate_and_clean_telemetry(
    df: pd.DataFrame,
    feature_columns: Sequence[str] = DEFAULT_FEATURES,
    label_column: str = "attack",
    require_labels: bool = True,
) -> Tuple[pd.DataFrame, ValidationReport]:
    """Validate schema, coerce types, reject malformed/out-of-range rows explicitly (R1)."""
    report = ValidationReport(input_rows=len(df), output_rows=0)
    required = list(feature_columns) + ([label_column] if require_labels else [])
    missing = [col for col in required if col not in df.columns]
    if missing:
        report.missing_columns = missing
        raise ValueError(f"Telemetry dataframe missing required columns: {missing}")

    work = df.copy()
    for col in feature_columns:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    if require_labels:
        work[label_column] = pd.to_numeric(work[label_column], errors="coerce")

    # Drop rows with missing values in required columns
    before = len(work)
    work = work.dropna(subset=required)
    report.dropped_missing_required = before - len(work)

    # Drop non-finite values (Inf / -Inf)
    before = len(work)
    finite_mask = np.isfinite(work[list(feature_columns)].to_numpy(dtype=float)).all(axis=1)
    work = work.loc[finite_mask]
    report.dropped_non_finite = before - len(work)

    # Drop out-of-range values
    before = len(work)
    range_mask = np.ones(len(work), dtype=bool)
    for col in feature_columns:
        if col in NUMERIC_BOUNDS:
            lo, hi = NUMERIC_BOUNDS[col]
            vals = work[col].to_numpy(dtype=float)
            range_mask &= (vals >= lo) & (vals <= hi)
    work = work.loc[range_mask]
    report.dropped_out_of_range = before - len(work)

    # Validate binary labels if present
    if require_labels:
        before = len(work)
        work = work.loc[work[label_column].isin([0, 1])].copy()
        work[label_column] = work[label_column].astype(int)
        report.dropped_invalid_labels = before - len(work)

    work = work.reset_index(drop=True)
    report.output_rows = len(work)
    if any(col in feature_columns for col in ("source", "target")):
        report.notes.append(
            "Warning: identifier columns ('source'/'target') included in features; "
            "may cause node memorization (Section V-A)."
        )
    return work, report


class MinMaxScalerCustom:
    """Min-max normalization (Eq. 8) fitted strictly on training data.

    Constant features (x_max - x_min == 0) are mapped to 0.0 without division errors.
    """

    def __init__(self) -> None:
        self.min_: Optional[np.ndarray] = None
        self.max_: Optional[np.ndarray] = None
        self.feature_names_: Optional[List[str]] = None

    def fit(self, X: np.ndarray | pd.DataFrame) -> "MinMaxScalerCustom":
        arr = self._to_array(X, save_names=True)
        self.min_ = np.min(arr, axis=0)
        self.max_ = np.max(arr, axis=0)
        return self

    def transform(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        if self.min_ is None or self.max_ is None:
            raise RuntimeError("Scaler must be fitted before transform().")
        arr = self._to_array(X, save_names=False)
        denom = self.max_ - self.min_
        safe_denom = np.where(denom == 0.0, 1.0, denom)
        scaled = (arr - self.min_) / safe_denom
        scaled[:, denom == 0.0] = 0.0
        return scaled

    def fit_transform(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "minmax",
            "min": None if self.min_ is None else self.min_.tolist(),
            "max": None if self.max_ is None else self.max_.tolist(),
            "feature_names": self.feature_names_,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MinMaxScalerCustom":
        obj = cls()
        obj.min_ = None if data["min"] is None else np.asarray(data["min"], dtype=float)
        obj.max_ = None if data["max"] is None else np.asarray(data["max"], dtype=float)
        obj.feature_names_ = data.get("feature_names")
        return obj

    def _to_array(self, X: np.ndarray | pd.DataFrame, save_names: bool) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            if save_names:
                self.feature_names_ = list(X.columns)
            return X.to_numpy(dtype=float)
        return np.asarray(X, dtype=float)


class RobustScalerCustom:
    """Robust median/IQR scaling (Eq. 9) fitted strictly on training data."""

    def __init__(self) -> None:
        self.median_: Optional[np.ndarray] = None
        self.iqr_: Optional[np.ndarray] = None
        self.feature_names_: Optional[List[str]] = None

    def fit(self, X: np.ndarray | pd.DataFrame) -> "RobustScalerCustom":
        arr = self._to_array(X, save_names=True)
        self.median_ = np.median(arr, axis=0)
        q75 = np.percentile(arr, 75, axis=0)
        q25 = np.percentile(arr, 25, axis=0)
        self.iqr_ = q75 - q25
        return self

    def transform(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        if self.median_ is None or self.iqr_ is None:
            raise RuntimeError("Scaler must be fitted before transform().")
        arr = self._to_array(X, save_names=False)
        safe_iqr = np.where(self.iqr_ == 0.0, 1.0, self.iqr_)
        scaled = (arr - self.median_) / safe_iqr
        scaled[:, self.iqr_ == 0.0] = 0.0
        return scaled

    def fit_transform(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "robust",
            "median": None if self.median_ is None else self.median_.tolist(),
            "iqr": None if self.iqr_ is None else self.iqr_.tolist(),
            "feature_names": self.feature_names_,
        }

    def _to_array(self, X: np.ndarray | pd.DataFrame, save_names: bool) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            if save_names:
                self.feature_names_ = list(X.columns)
            return X.to_numpy(dtype=float)
        return np.asarray(X, dtype=float)


def split_by_group(
    df: pd.DataFrame,
    group_col: str = "scenario_id",
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    seed: int = 42,
    holdout_unseen_in_test: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset strictly by scenario/run/episode group to prevent leakage (Section V-A).

    If `attack_family` contains 'unseen_*' rows and `holdout_unseen_in_test=True`,
    groups carrying unseen attacks are routed exclusively to the test split so open-set
    evaluation genuinely measures unfamiliar behavior.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")
    if group_col not in df.columns:
        raise ValueError(
            f"Leakage-prevention split requires group column '{group_col}' "
            f"(available: {list(df.columns)})."
        )

    rng = np.random.default_rng(seed)
    unseen_groups: List[Any] = []
    known_attack_groups: List[Any] = []
    benign_like_groups: List[Any] = []

    has_family = "attack_family" in df.columns
    has_label = "attack" in df.columns
    for g_id, sub in df.groupby(group_col, sort=True):
        is_unseen = (
            holdout_unseen_in_test
            and has_family
            and sub["attack_family"].astype(str).str.startswith("unseen_").any()
        )
        if is_unseen:
            unseen_groups.append(g_id)
        elif has_label and (sub["attack"] == 1).any():
            known_attack_groups.append(g_id)
        else:
            benign_like_groups.append(g_id)

    rng.shuffle(known_attack_groups)
    rng.shuffle(benign_like_groups)
    n_reg = len(known_attack_groups) + len(benign_like_groups)
    if n_reg < 3:
        raise ValueError(f"Need at least 3 regular groups to create train/val/test splits, got {n_reg}.")

    def _partition(groups: List[Any]) -> Tuple[List[Any], List[Any], List[Any]]:
        if not groups:
            return [], [], []
        n = len(groups)
        if n >= 3:
            nt = max(1, int(round(n * train_ratio)))
            nv = max(1, int(round(n * val_ratio)))
            if nt + nv >= n:
                nv = 1
                nt = max(1, n - 2)
            return groups[:nt], groups[nt : nt + nv], groups[nt + nv :]
        if n == 2:
            return [groups[0]], [groups[1]], []
        return [groups[0]], [], []

    ka_tr, ka_va, ka_te = _partition(known_attack_groups)
    bn_tr, bn_va, bn_te = _partition(benign_like_groups)

    train_groups = set(ka_tr + bn_tr)
    val_groups = set(ka_va + bn_va)
    test_groups = set(ka_te + bn_te + unseen_groups)

    train_df = df[df[group_col].isin(train_groups)].reset_index(drop=True)
    val_df = df[df[group_col].isin(val_groups)].reset_index(drop=True)
    test_df = df[df[group_col].isin(test_groups)].reset_index(drop=True)
    return train_df, val_df, test_df
