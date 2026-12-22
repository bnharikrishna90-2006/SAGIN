"""Tests for R1 preprocessing, leakage-free splitting, detectors, and secure model adaptation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cisha_sagin.data.preprocessing import (
    DEFAULT_FEATURES,
    MinMaxScalerCustom,
    RobustScalerCustom,
    split_by_group,
    validate_and_clean_telemetry,
)
from cisha_sagin.data.synthetic import generate_synthetic_sagin_dataset
from cisha_sagin.detection.adaptation import (
    IncidentBufferEntry,
    ModelRegistry,
    ProtectedIncidentBuffer,
)
from cisha_sagin.detection.anomaly import IsolationForestDetector
from cisha_sagin.detection.clustering import KMeansStateClusterer
from cisha_sagin.detection.xgb_classifier import XGBAttackDetector
from cisha_sagin.models import NodeRole


def test_r1_malformed_and_out_of_range_rows_dropped_explicitly() -> None:
    df = pd.DataFrame(
        [
            {"packetcount": 100, "latency": 20, "throughput": 10, "packetlossrate": 0.05, "hopcount": 2, "rssi": -60, "battery": 80, "attack": 0},
            {"packetcount": -5, "latency": 20, "throughput": 10, "packetlossrate": 0.05, "hopcount": 2, "rssi": -60, "battery": 80, "attack": 0},
            {"packetcount": 100, "latency": np.inf, "throughput": 10, "packetlossrate": 0.05, "hopcount": 2, "rssi": -60, "battery": 80, "attack": 0},
            {"packetcount": "bad", "latency": 20, "throughput": 10, "packetlossrate": 0.05, "hopcount": 2, "rssi": -60, "battery": 80, "attack": 1},
            {"packetcount": 100, "latency": 20, "throughput": 10, "packetlossrate": 1.5, "hopcount": 2, "rssi": -60, "battery": 80, "attack": 1},
            {"packetcount": 100, "latency": 20, "throughput": 10, "packetlossrate": 0.1, "hopcount": 2, "rssi": -60, "battery": 50, "attack": 9},
        ]
    )
    clean, report = validate_and_clean_telemetry(df, feature_columns=DEFAULT_FEATURES)
    assert len(clean) == 1
    assert report.dropped_missing_required == 1
    assert report.dropped_non_finite == 1
    assert report.dropped_out_of_range == 2
    assert report.dropped_invalid_labels == 1


def test_scalers_handle_constant_features_without_nan() -> None:
    X = np.array([[5.0, 10.0], [5.0, 20.0], [5.0, 30.0]])
    mm = MinMaxScalerCustom().fit_transform(X)
    rb = RobustScalerCustom().fit_transform(X)
    assert np.isfinite(mm).all() and np.all(mm[:, 0] == 0.0)
    assert np.isfinite(rb).all() and np.all(rb[:, 0] == 0.0)


def test_leakage_free_group_split_separates_scenarios_and_unseen() -> None:
    df = generate_synthetic_sagin_dataset(n_scenarios=18, steps_per_scenario=20, seed=7)
    train_df, val_df, test_df = split_by_group(df, seed=7, holdout_unseen_in_test=True)
    tr_g = set(train_df["scenario_id"])
    va_g = set(val_df["scenario_id"])
    te_g = set(test_df["scenario_id"])
    assert tr_g.isdisjoint(va_g) and tr_g.isdisjoint(te_g) and va_g.isdisjoint(te_g)
    assert not train_df["attack_family"].str.startswith("unseen_").any()
    assert not val_df["attack_family"].str.startswith("unseen_").any()
    assert test_df["attack_family"].str.startswith("unseen_").any()


def test_hybrid_detection_pipeline_smoke() -> None:
    df = generate_synthetic_sagin_dataset(n_scenarios=15, steps_per_scenario=40, seed=11)
    clean, _ = validate_and_clean_telemetry(df, feature_columns=DEFAULT_FEATURES)
    tr, va, te = split_by_group(clean, seed=11)
    scaler = MinMaxScalerCustom().fit(tr[DEFAULT_FEATURES])
    X_tr, X_va, X_te = scaler.transform(tr[DEFAULT_FEATURES]), scaler.transform(va[DEFAULT_FEATURES]), scaler.transform(te[DEFAULT_FEATURES])
    y_tr, y_va = tr["attack"].to_numpy(), va["attack"].to_numpy()

    km = KMeansStateClusterer(n_clusters=3, seed=11).fit(X_tr)
    xgb = XGBAttackDetector(n_estimators=30, seed=11, calibrate=True).fit(
        km.augment_features(X_tr), y_tr, km.augment_features(X_va), y_va
    )
    iso = IsolationForestDetector(n_estimators=40, max_samples=64, seed=11).fit(X_tr[y_tr == 0], X_va[y_va == 0])
    p = xgb.predict_proba(km.augment_features(X_te))
    s = iso.anomaly_score(X_te)
    assert np.all((p >= 0.0) & (p <= 1.0))
    assert np.all((s >= 0.0) & (s <= 1.0))


def test_incident_buffer_blocks_untrusted_sources_and_registry_rolls_back() -> None:
    buf = ProtectedIncidentBuffer()
    ok = buf.record(IncidentBufferEntry(1.0, "uav-good", [0.1, 0.9], 0.8, 0.2, True, True))
    bad = buf.record(IncidentBufferEntry(2.0, "uav-bad", [0.9, 0.9], 0.9, 0.1, True, True), compromised_sources={"uav-bad"})
    unverified = buf.record(IncidentBufferEntry(3.0, "uav-x", [0.5, 0.5], 0.8, 0.1, False, True))
    assert ok and not bad and not unverified
    assert len(buf.entries) == 1 and buf.rejected_untrusted_count == 2

    reg = ModelRegistry(signing_key=b"model-signing-key-0123456789abcd", min_validation_f1=0.75)
    b1, b2 = b"model-v1-bytes", b"model-v2-bytes"
    a1 = reg.sign_artifact("v1", b1, {"val_f1": 0.88})
    a2 = reg.sign_artifact("v2", b2, {"val_f1": 0.92})

    # Unauthorized role denied
    assert not reg.deploy(a1, b1, "uav-1", NodeRole.REGULAR_UAV)[0]
    # Tampered bytes denied
    assert not reg.deploy(a1, b"tampered", "mua-1", NodeRole.MODEL_UPDATE_AUTHORITY)[0]
    # Valid deployments + rollback
    assert reg.deploy(a1, b1, "mua-1", NodeRole.MODEL_UPDATE_AUTHORITY)[0]
    assert reg.deploy(a2, b2, "mua-1", NodeRole.MODEL_UPDATE_AUTHORITY)[0]
    assert reg.active.version == "v2"
    assert reg.rollback()[0] and reg.active.version == "v1"
