"""Isolation Forest open-set anomaly detector (Section V-E, Eq. 15-16, Fig. 7).

Anomaly detection flags unusual behavior outside the learned normal distribution;
it does NOT prove malicious intent or guarantee zero-day detection.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from sklearn.ensemble import IsolationForest


EULER_MASCHERONI = 0.5772


def harmonic_approx(k: int) -> float:
    """Harmonic number approximation H(k) ~ ln(k) + 0.5772 as used in Section V-E."""
    if k <= 0:
        raise ValueError("k must be positive.")
    return math.log(k) + EULER_MASCHERONI


def avg_path_length_c(n: int) -> float:
    """Expected path length c(n) = 2*H(n-1) - 2*(n-1)/n of an unsuccessful BST search (Eq. 15)."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * harmonic_approx(n - 1) - (2.0 * (n - 1) / n)


def isolation_anomaly_score(mean_path_length: float, subsample_size: int = 256) -> float:
    """Exact Isolation Forest anomaly score s_a(x) = 2^(-E[h(x)] / c(n)) (Eq. 15)."""
    c_n = avg_path_length_c(subsample_size)
    if c_n <= 0.0:
        return 0.0
    return float(2.0 ** (-mean_path_length / c_n))


def equivalent_path_threshold(tau_a: float, subsample_size: int = 256) -> float:
    """Mean path length corresponding to anomaly threshold tau_a: E[h] = -c(n)*log2(tau_a)."""
    if not (0.0 < tau_a <= 1.0):
        raise ValueError("tau_a must lie in (0, 1].")
    return float(-avg_path_length_c(subsample_size) * math.log2(tau_a))


class IsolationForestDetector:
    """Sklearn Isolation Forest wrapper exposing normalized anomaly scores in [0, 1]."""

    def __init__(
        self,
        n_estimators: int = 150,
        max_samples: int = 256,
        seed: int = 42,
        threshold_quantile: float = 0.95,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.seed = seed
        self.threshold_quantile = threshold_quantile
        self.model = IsolationForest(
            n_estimators=n_estimators,
            max_samples=max_samples,
            contamination="auto",
            random_state=seed,
            n_jobs=1,
        )
        self.threshold: float = 0.53
        self._fitted = False

    def fit(
        self,
        X_normal_train: np.ndarray,
        X_normal_val: Optional[np.ndarray] = None,
    ) -> "IsolationForestDetector":
        """Fit on normal (benign) training observations; choose tau_a on validation benign rows."""
        self.model.fit(X_normal_train)
        self._fitted = True
        ref = X_normal_val if X_normal_val is not None and len(X_normal_val) > 0 else X_normal_train
        val_scores = self.anomaly_score(ref)
        self.threshold = float(np.quantile(val_scores, self.threshold_quantile))
        return self

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Convert sklearn score_samples (negative of Eq. 15 score) to s_a(x) in [0, 1]."""
        if not self._fitted:
            raise RuntimeError("IsolationForestDetector must be fitted before scoring.")
        # sklearn's score_samples returns -2^(-E[h(x)] / c(n)) directly!
        raw = -self.model.score_samples(X)
        return np.clip(raw, 0.0, 1.0)

    def predict(self, X: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        """Flag unfamiliar behavior: a_i = 1[s_a(x_i) >= tau_a] (Eq. 16)."""
        tau = self.threshold if threshold is None else threshold
        return (self.anomaly_score(X) >= tau).astype(int)
