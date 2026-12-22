"""Hybrid threat detection and secure model adaptation (Sections IV-A, IV-F, V-C..E)."""

from __future__ import annotations

from cisha_sagin.detection.adaptation import (
    IncidentBufferEntry,
    ModelArtifact,
    ModelRegistry,
    ProtectedIncidentBuffer,
)
from cisha_sagin.detection.anomaly import (
    IsolationForestDetector,
    avg_path_length_c,
    equivalent_path_threshold,
    harmonic_approx,
    isolation_anomaly_score,
)
from cisha_sagin.detection.clustering import (
    KMeansStateClusterer,
    kmeans_single_iteration,
)
from cisha_sagin.detection.xgb_classifier import (
    XGBAttackDetector,
    binary_logistic_loss,
    sigmoid,
    tree_regularization,
)

__all__ = [
    "IncidentBufferEntry",
    "IsolationForestDetector",
    "KMeansStateClusterer",
    "ModelArtifact",
    "ModelRegistry",
    "ProtectedIncidentBuffer",
    "XGBAttackDetector",
    "avg_path_length_c",
    "binary_logistic_loss",
    "equivalent_path_threshold",
    "harmonic_approx",
    "isolation_anomaly_score",
    "kmeans_single_iteration",
    "sigmoid",
    "tree_regularization",
]
