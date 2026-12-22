"""Security, network, calibration, and recovery metrics (Section VI-D, Eq. 20-25)."""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def classification_metrics_from_counts(tp: int, tn: int, fp: int, fn: int) -> Dict[str, float]:
    """Exact implementations of Eq. 20-22 plus Macro-F1 and Balanced Accuracy."""
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom > 0 else 0.0

    # Negative (benign) class for Macro-F1 & Balanced Accuracy
    prec_neg = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    rec_neg = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1_neg = (2.0 * prec_neg * rec_neg / (prec_neg + rec_neg)) if (prec_neg + rec_neg) > 0 else 0.0
    macro_f1 = 0.5 * (f1 + f1_neg)
    balanced_accuracy = 0.5 * (recall + rec_neg)

    return {
        "n": float(total),
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "fpr": float(fpr),
        "f1": float(f1),
        "mcc": float(mcc),
        "benign_precision": float(prec_neg),
        "benign_recall": float(rec_neg),
        "benign_f1": float(f1_neg),
        "macro_f1": float(macro_f1),
        "balanced_accuracy": float(balanced_accuracy),
    }


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width confidence bins."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probs, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        if np.any(mask):
            conf = float(np.mean(p[mask]))
            acc = float(np.mean(y[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return float(ece)


def classification_metrics_from_arrays(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_pred, dtype=int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    metrics = classification_metrics_from_counts(tp, tn, fp, fn)
    if probs is not None and len(np.unique(y)) == 2:
        p = np.asarray(probs, dtype=float)
        metrics["roc_auc"] = float(roc_auc_score(y, p))
        metrics["pr_auc"] = float(average_precision_score(y, p))
        metrics["brier"] = float(np.mean((p - y) ** 2))
        metrics["ece"] = expected_calibration_error(y, p)
    return metrics


def packet_delivery_ratio(n_recv: int, n_sent: int) -> float:
    """Eq. 23: PDR = (N_recv / N_sent) * 100%."""
    if n_sent <= 0:
        return 0.0
    return float((n_recv / n_sent) * 100.0)


def average_latency(tx_times: Sequence[float], rx_times: Sequence[float]) -> float:
    """Eq. 23: mean end-to-end delay across received packets."""
    if len(tx_times) == 0 or len(tx_times) != len(rx_times):
        return 0.0
    return float(np.mean([rx - tx for tx, rx in zip(tx_times, rx_times)]))


def recovery_time(t_detect: float, t_verified: float) -> float:
    """Eq. 24: T_rec = t_verified - t_detect."""
    return float(t_verified - t_detect)


def unnecessary_quarantine_rate(benign_quarantined: int, total_quarantined: int) -> float:
    """Eq. 24: U_q = benign_nodes_quarantined / all_nodes_quarantined."""
    if total_quarantined <= 0:
        return 0.0
    return float(benign_quarantined / total_quarantined)


def relative_change_pct(x_en: float, x_e1: float) -> float:
    """Eq. 25: Delta_X = ((X_En - X_E1) / X_E1) * 100%."""
    if x_e1 == 0.0:
        return 0.0
    return float(((x_en - x_e1) / x_e1) * 100.0)
