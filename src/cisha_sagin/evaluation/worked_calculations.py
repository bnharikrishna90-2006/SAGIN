"""Exact verification of all 10 worked calculations in Section VI-E.

All numeric inputs are the SYNTHETIC/ILLUSTRATIVE worked examples printed in the
paper; they verify mathematical correctness of the implementation and are NOT
measured NS-3 or Raspberry Pi results.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from cisha_sagin.coordination.failover import successor_score
from cisha_sagin.data.preprocessing import MinMaxScalerCustom
from cisha_sagin.detection.anomaly import (
    avg_path_length_c,
    equivalent_path_threshold,
    harmonic_approx,
    isolation_anomaly_score,
)
from cisha_sagin.detection.clustering import kmeans_single_iteration
from cisha_sagin.detection.xgb_classifier import binary_logistic_loss, sigmoid, tree_regularization
from cisha_sagin.evaluation.metrics import (
    classification_metrics_from_counts,
    packet_delivery_ratio,
    recovery_time,
    relative_change_pct,
    unnecessary_quarantine_rate,
)
from cisha_sagin.recovery.ppo import ppo_clipped_objective
from cisha_sagin.risk.fusion import classify_response_zone, four_term_risk, three_term_risk


def _check(name: str, computed: float, expected: float, tol: float = 1e-3) -> Dict[str, Any]:
    return {
        "calculation": name,
        "computed": round(float(computed), 6),
        "paper_expected": expected,
        "abs_diff": round(abs(float(computed) - expected), 6),
        "passed": abs(float(computed) - expected) <= tol,
    }


def run_all_worked_calculations() -> List[Dict[str, Any]]:
    """Verify every single worked calculation (1)-(10) from Section VI-E."""
    checks: List[Dict[str, Any]] = []

    # 1) Min-max normalization
    scaler = MinMaxScalerCustom().fit(np.array([[10.0], [210.0]]))
    x_norm = float(scaler.transform(np.array([[80.0]]))[0, 0])
    checks.append(_check("1. Min-max normalization (x=80 in [10,210])", x_norm, 0.35, tol=1e-6))

    # 2) K-means, one iteration
    pts = np.array([[0.10, 0.10], [0.20, 0.10], [0.15, 0.20], [0.80, 0.70], [0.90, 0.80], [0.85, 0.90]])
    c0 = np.array([[0.10, 0.10], [0.90, 0.80]])
    km = kmeans_single_iteration(pts, c0)
    checks.append(_check("2a. K-means initial J_KM", km.inertia_before, 0.0550, tol=1e-4))
    checks.append(_check("2b. K-means updated J_KM", km.inertia_after, 0.0367, tol=1e-3))
    checks.append(_check("2c. K-means mu_1[0]", km.new_centroids[0, 0], 0.150, tol=1e-3))
    checks.append(_check("2d. K-means mu_1[1]", km.new_centroids[0, 1], 0.133, tol=1e-3))
    checks.append(_check("2e. K-means mu_2[0]", km.new_centroids[1, 0], 0.850, tol=1e-3))
    checks.append(_check("2f. K-means mu_2[1]", km.new_centroids[1, 1], 0.800, tol=1e-3))
    assert km.converged, "K-means worked example must converge in 1 iteration."

    # 3) XGBoost probability, loss, regularization
    p1 = float(sigmoid(1.2))
    p2 = float(sigmoid(-2.0))
    checks.append(_check("3a. XGB sigmoid(1.2)", p1, 0.7685, tol=1e-4))
    checks.append(_check("3b. XGB loss(y=1, a=1.2)", binary_logistic_loss(1.0, p1), 0.2633, tol=1e-4))
    checks.append(_check("3c. XGB sigmoid(-2.0)", p2, 0.1192, tol=1e-4))
    checks.append(_check("3d. XGB loss(y=0, a=-2.0)", binary_logistic_loss(0.0, p2), 0.1269, tol=1e-4))
    checks.append(_check("3e. XGB Omega(T=4, w=[0.8,-0.4,0.3,0.5])", tree_regularization([0.8, -0.4, 0.3, 0.5], 1.0, 1.0), 4.57, tol=1e-6))

    # 4) Classifier metrics from Fig. 6 confusion matrix
    m = classification_metrics_from_counts(tp=449, tn=1330, fp=5, fn=16)
    checks.append(_check("4a. Accuracy", m["accuracy"], 0.9883, tol=1e-4))
    checks.append(_check("4b. Precision", m["precision"], 0.9890, tol=1e-4))
    checks.append(_check("4c. Recall", m["recall"], 0.9656, tol=1e-4))
    checks.append(_check("4d. FPR", m["fpr"], 0.0037, tol=1e-4))
    checks.append(_check("4e. F1", m["f1"], 0.9771, tol=1e-4))
    checks.append(_check("4f. MCC", m["mcc"], 0.9694, tol=1e-4))
    checks.append(_check("4g. Macro-F1", m["macro_f1"], 0.9847, tol=1e-4))
    checks.append(_check("4h. Balanced Accuracy", m["balanced_accuracy"], 0.9809, tol=1e-4))

    # 5) Isolation Forest score (n=256)
    checks.append(_check("5a. H(255)", harmonic_approx(255), 6.1185, tol=1e-3))
    checks.append(_check("5b. c(256)", avg_path_length_c(256), 10.2448, tol=1e-3))
    checks.append(_check("5c. s_a(E[h]=6)", isolation_anomaly_score(6.0, 256), 0.666, tol=1e-3))
    checks.append(_check("5d. s_a(E[h]=10)", isolation_anomaly_score(10.0, 256), 0.508, tol=1e-3))
    checks.append(
        _check(
            "5e. E[h] threshold for tau_a=0.53 (exact; paper prints 9.31)",
            equivalent_path_threshold(0.53, 256),
            9.3835,
            tol=1e-3,
        )
    )

    # 6) Three-term risk fusion
    checks.append(_check("6a. 3-term likely attack", three_term_risk(0.9, 0.6, 0.8), 0.79, tol=1e-6))
    checks.append(_check("6b. 3-term congestion", three_term_risk(0.2, 0.7, 0.0), 0.31, tol=1e-6))
    checks.append(_check("6c. 3-term ambiguous", three_term_risk(0.3, 0.6, 0.5), 0.43, tol=1e-6))

    # 7) Four-term risk fusion + hard MAC rejection bypass
    checks.append(_check("7a. 4-term benign link", four_term_risk(0.05, 0.15, 0.0, 0.05), 0.070, tol=1e-6))
    checks.append(_check("7b. 4-term congestion", four_term_risk(0.15, 0.45, 0.0, 0.10), 0.205, tol=1e-6))
    checks.append(_check("7c. 4-term known attack", four_term_risk(0.95, 0.60, 1.0, 0.10), 0.770, tol=1e-6))
    checks.append(_check("7d. 4-term unseen attack", four_term_risk(0.15, 0.80, 0.75, 0.20), 0.470, tol=1e-6))
    checks.append(_check("7e. 4-term stale telemetry", four_term_risk(0.10, 0.30, 0.0, 0.90), 0.220, tol=1e-6))
    hard_zone = classify_response_zone(0.29, mac_verified=False)
    checks.append(_check("7f. Hard MAC reject overrides R=0.29", 1.0 if hard_zone.value == "hard_reject" else 0.0, 1.0, tol=1e-6))

    # 8) Commander successor selection
    sa, la = successor_score(0.9, 0.8, 0.7, 0.5, 0.6, tau_max_sec=2.0)
    sb, lb = successor_score(0.7, 0.9, 0.9, 1.0, 0.8, tau_max_sec=2.0)
    _, lc = successor_score(0.8, 0.8, 0.8, 2.4, 0.8, tau_max_sec=2.0)
    checks.append(_check("8a. Candidate A latency L_A", la, 0.75, tol=1e-6))
    checks.append(_check("8b. Candidate A score S_A", sa, 0.7825, tol=1e-6))
    checks.append(_check("8c. Candidate B latency L_B", lb, 0.50, tol=1e-6))
    checks.append(_check("8d. Candidate B score S_B", sb, 0.7700, tol=1e-6))
    checks.append(_check("8e. Candidate C latency L_C (rejected)", lc, 0.0, tol=1e-6))

    # 9) PPO clipped surrogate objective
    checks.append(_check("9a. PPO clip (r=1.3, A=+2)", ppo_clipped_objective(1.3, 2.0, 0.2), 2.4, tol=1e-6))
    checks.append(_check("9b. PPO clip (r=1.3, A=-1)", ppo_clipped_objective(1.3, -1.0, 0.2), -1.3, tol=1e-6))

    # 10) Network-metric arithmetic
    checks.append(_check("10a. PDR (4650/5000)", packet_delivery_ratio(4650, 5000), 93.0, tol=1e-6))
    checks.append(_check("10b. T_rec (14.4 - 12.0)", recovery_time(12.0, 14.4), 2.4, tol=1e-6))
    checks.append(_check("10c. U_q (1/4)", unnecessary_quarantine_rate(1, 4), 0.25, tol=1e-6))
    checks.append(_check("10d. Delta_PDR (95.5 vs 93.0)", relative_change_pct(95.5, 93.0), 2.688172, tol=1e-3))

    return checks
