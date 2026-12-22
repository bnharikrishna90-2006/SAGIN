"""XGBoost supervised known-attack detector (Section V-D, Eq. 11-14, Fig. 5-6)."""

from __future__ import annotations

import warnings
from typing import Optional, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression


def sigmoid(a: float | np.ndarray) -> float | np.ndarray:
    """Logistic link function Eq. 11."""
    return 1.0 / (1.0 + np.exp(-a))


def binary_logistic_loss(y_true: float, p_hat: float, eps: float = 1e-12) -> float:
    """Per-sample binary logistic loss Eq. 12."""
    p = float(np.clip(p_hat, eps, 1.0 - eps))
    return float(-(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


def tree_regularization(
    leaf_weights: Sequence[float],
    gamma: float = 1.0,
    reg_lambda: float = 1.0,
) -> float:
    """XGBoost tree complexity penalty Omega(f) Eq. 13."""
    t = len(leaf_weights)
    sum_sq = sum(float(w) ** 2 for w in leaf_weights)
    return float(gamma * t + 0.5 * reg_lambda * sum_sq)


class XGBAttackDetector:
    """Supervised XGBoost classifier with optional validation-split calibration & threshold tuning."""

    def __init__(
        self,
        n_estimators: int = 120,
        max_depth: int = 4,
        learning_rate: float = 0.08,
        subsample: float = 0.85,
        colsample_bytree: float = 0.85,
        reg_lambda: float = 1.0,
        gamma: float = 0.1,
        seed: int = 42,
        calibrate: bool = False,
        calibration_method: str = "sigmoid",
        backend: str = "auto",
    ) -> None:
        self.calibrate = calibrate
        self.calibration_method = calibration_method
        self.threshold: float = 0.5
        self._calibrator: Optional[LogisticRegression] = None
        self._isotonic = None
        self.backend_name: str = ""
        self.model = self._build_model(
            backend=backend,
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_lambda=reg_lambda,
            gamma=gamma,
            seed=seed,
        )
        self._fitted = False

    def _build_model(
        self,
        backend: str,
        n_estimators: int,
        max_depth: int,
        learning_rate: float,
        subsample: float,
        colsample_bytree: float,
        reg_lambda: float,
        gamma: float,
        seed: int,
    ):
        if backend not in ("auto", "xgboost", "hist_gb"):
            raise ValueError(f"Unsupported backend: {backend}")
        if backend in ("auto", "xgboost"):
            try:
                from xgboost import XGBClassifier

                self.backend_name = "xgboost"
                return XGBClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=learning_rate,
                    subsample=subsample,
                    colsample_bytree=colsample_bytree,
                    reg_lambda=reg_lambda,
                    gamma=gamma,
                    random_state=seed,
                    eval_metric="logloss",
                    n_jobs=1,
                )
            except Exception as exc:
                if backend == "xgboost":
                    raise
                warnings.warn(
                    f"XGBoost unavailable ({type(exc).__name__}: missing OpenMP/libomp?); "
                    "falling back to sklearn HistGradientBoostingClassifier for this run.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        from sklearn.ensemble import HistGradientBoostingClassifier

        self.backend_name = "sklearn_hist_gb_fallback"
        return HistGradientBoostingClassifier(
            max_iter=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            l2_regularization=reg_lambda,
            random_state=seed,
        )

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        target_max_fpr: float = 0.05,
    ) -> "XGBAttackDetector":
        self.model.fit(X_train, y_train)
        self._fitted = True

        if X_val is not None and y_val is not None and len(np.unique(y_val)) == 2:
            raw_val_probs = self.model.predict_proba(X_val)[:, 1]
            if self.calibrate:
                self._fit_calibrator(raw_val_probs, y_val)
                val_probs = self._apply_calibration(raw_val_probs)
            else:
                val_probs = raw_val_probs
            self.threshold = self.select_threshold(y_val, val_probs, target_max_fpr=target_max_fpr)
        return self

    def _fit_calibrator(self, raw_probs: np.ndarray, y_val: np.ndarray) -> None:
        if self.calibration_method == "isotonic":
            from sklearn.isotonic import IsotonicRegression

            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(raw_probs, y_val)
            self._isotonic = iso
            self._calibrator = None
        else:
            # Platt scaling on logit scores (matches sigmoid calibration in E3)
            clipped = np.clip(raw_probs, 1e-6, 1.0 - 1e-6)
            logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
            lr = LogisticRegression(C=1.0, solver="lbfgs")
            lr.fit(logits, y_val)
            self._calibrator = lr
            self._isotonic = None

    def _apply_calibration(self, raw_probs: np.ndarray) -> np.ndarray:
        if self._isotonic is not None:
            return np.clip(self._isotonic.predict(raw_probs), 0.0, 1.0)
        if self._calibrator is not None:
            clipped = np.clip(raw_probs, 1e-6, 1.0 - 1e-6)
            logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
            return self._calibrator.predict_proba(logits)[:, 1]
        return raw_probs

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("XGBAttackDetector must be fitted before predict_proba().")
        raw_probs = self.model.predict_proba(X)[:, 1]
        if self.calibrate:
            return self._apply_calibration(raw_probs)
        return raw_probs

    def predict(self, X: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        tau = self.threshold if threshold is None else threshold
        return (self.predict_proba(X) >= tau).astype(int)

    @staticmethod
    def select_threshold(
        y_val: np.ndarray,
        probs: np.ndarray,
        target_max_fpr: float = 0.05,
    ) -> float:
        """Select tau_c on validation data maximizing F1 subject to FPR <= target_max_fpr (Eq. 14)."""
        y = np.asarray(y_val, dtype=int)
        p = np.asarray(probs, dtype=float)
        best_tau = 0.5
        best_f1 = -1.0
        for tau in np.linspace(0.05, 0.95, 91):
            pred = (p >= tau).astype(int)
            tp = int(np.sum((pred == 1) & (y == 1)))
            fp = int(np.sum((pred == 1) & (y == 0)))
            fn = int(np.sum((pred == 0) & (y == 1)))
            tn = int(np.sum((pred == 0) & (y == 0)))
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            if fpr > target_max_fpr:
                continue
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
            if f1 > best_f1 + 1e-9 or (abs(f1 - best_f1) <= 1e-9 and abs(tau - 0.5) < abs(best_tau - 0.5)):
                best_f1 = f1
                best_tau = float(round(tau, 4))
        return best_tau
