"""Tests for Requirements R4, R5, R6, Table III threats, and Table IV RBAC matrix."""

from __future__ import annotations

import pytest

from cisha_sagin.models import NodeRole, ResponseZone
from cisha_sagin.risk.fusion import RiskFusionEngine
from cisha_sagin.security.messaging import KeyStore, MessageSecurityLayer
from cisha_sagin.security.rbac import AuthContext, Operation, check_authorization


def _make_sec() -> MessageSecurityLayer:
    ks = KeyStore()
    ks.provision("uav-1", NodeRole.REGULAR_UAV)
    ks.provision("coord-1", NodeRole.CLUSTER_COORDINATOR)
    ks.provision("cmd-1", NodeRole.COMMANDER)
    ks.provision("mua-1", NodeRole.MODEL_UPDATE_AUTHORITY)
    return MessageSecurityLayer(ks, auth_mode="hmac_sha256", max_clock_skew_sec=5.0, current_epoch=2)


def test_r4_valid_and_tampered_messages() -> None:
    sec = _make_sec()
    msg = sec.sign("uav-1", "cmd-1", "telemetry", 1, 100.0, {"latency": 22.0})
    ok = sec.verify(msg, now_ts=101.0, operation=Operation.SUBMIT_TELEMETRY)
    assert ok.accepted and not ok.hard_reject

    # Tamper payload
    bad_payload = sec.sign("uav-1", "cmd-1", "telemetry", 2, 101.0, {"latency": 22.0})
    bad_payload.payload["latency"] = 999.0
    res = sec.verify(bad_payload, now_ts=101.5, operation=Operation.SUBMIT_TELEMETRY)
    assert not res.accepted and res.hard_reject and "HMAC" in res.reason

    # Tamper header metadata (must be authenticated together with payload)
    bad_header = sec.sign("uav-1", "cmd-1", "telemetry", 3, 102.0, {"latency": 22.0})
    bad_header.destination_id = "attacker"
    res_hdr = sec.verify(bad_header, now_ts=102.5, operation=Operation.SUBMIT_TELEMETRY)
    assert not res_hdr.accepted and res_hdr.hard_reject


def test_r4_unknown_revoked_and_rotated_key() -> None:
    sec = _make_sec()
    m_old_key = sec.sign("uav-1", "cmd-1", "telemetry", 1, 100.0, {"ok": 1})
    sec.key_store.rotate("uav-1")
    res_stale_key = sec.verify(m_old_key, now_ts=100.5)
    assert not res_stale_key.accepted and res_stale_key.hard_reject

    sec.key_store.revoke("uav-1")
    with pytest.raises(PermissionError):
        sec.sign("uav-1", "cmd-1", "telemetry", 2, 101.0, {"ok": 1})


def test_r5_replay_and_freshness_protection() -> None:
    sec = _make_sec()
    msg = sec.sign("uav-1", "cmd-1", "telemetry", 10, 100.0, {"rssi": -60})
    assert sec.verify(msg, now_ts=100.2).accepted

    # Exact replay (same msg_id & seq)
    rep = sec.verify(msg, now_ts=100.3)
    assert not rep.accepted and rep.hard_reject and "replay" in rep.reason.lower()

    # Lower sequence number with fresh msg_id
    low_seq = sec.sign("uav-1", "cmd-1", "telemetry", 9, 100.4, {"rssi": -60})
    res_low = sec.verify(low_seq, now_ts=100.5)
    assert not res_low.accepted and res_low.hard_reject

    # Stale timestamp outside clock skew window
    stale = sec.sign("uav-1", "cmd-1", "telemetry", 11, 50.0, {"rssi": -60})
    res_stale = sec.verify(stale, now_ts=100.5)
    assert not res_stale.accepted and res_stale.hard_reject and "skew" in res_stale.reason.lower()


def test_stale_leadership_epoch_rejected() -> None:
    sec = _make_sec()  # current_epoch=2
    old_cmd = sec.sign("cmd-1", "uav-1", "route", 1, 100.0, {"path": ["uav-1", "gs"]}, leadership_epoch=1)
    res = sec.verify(
        old_cmd,
        now_ts=100.2,
        operation=Operation.EXECUTE_GLOBAL_ROUTING_CHANGES,
        auth_context=AuthContext(safety_checked=True),
    )
    assert not res.accepted and res.hard_reject and "epoch" in res.reason.lower()


def test_r6_table_iv_rbac_matrix() -> None:
    # Regular UAV cannot approve model updates or global leadership transitions
    assert not check_authorization(NodeRole.REGULAR_UAV, Operation.APPROVE_PRODUCTION_MODEL_UPDATE)[0]
    assert not check_authorization(NodeRole.REGULAR_UAV, Operation.APPROVE_GLOBAL_LEADERSHIP_TRANSITION)[0]
    assert not check_authorization(NodeRole.REGULAR_UAV, Operation.AUTHORIZE_QUARANTINED_REJOIN)[0]
    assert check_authorization(NodeRole.REGULAR_UAV, Operation.SUBMIT_TELEMETRY)[0]
    assert check_authorization(NodeRole.REGULAR_UAV, Operation.REPORT_SUSPECTED_ATTACK)[0]

    # Commander requires safety checks for global routing & separate authority for model updates
    assert not check_authorization(NodeRole.COMMANDER, Operation.EXECUTE_GLOBAL_ROUTING_CHANGES, AuthContext(safety_checked=False))[0]
    assert check_authorization(NodeRole.COMMANDER, Operation.EXECUTE_GLOBAL_ROUTING_CHANGES, AuthContext(safety_checked=True))[0]
    assert not check_authorization(NodeRole.COMMANDER, Operation.APPROVE_PRODUCTION_MODEL_UPDATE)[0]
    assert check_authorization(NodeRole.COMMANDER, Operation.APPROVE_PRODUCTION_MODEL_UPDATE, AuthContext(separately_authorized=True))[0]

    # Model update authority can approve model updates but cannot enforce quarantine or report attacks
    assert check_authorization(NodeRole.MODEL_UPDATE_AUTHORITY, Operation.APPROVE_PRODUCTION_MODEL_UPDATE)[0]
    assert not check_authorization(NodeRole.MODEL_UPDATE_AUTHORITY, Operation.ENFORCE_QUARANTINE)[0]
    assert not check_authorization(NodeRole.MODEL_UPDATE_AUTHORITY, Operation.REPORT_SUSPECTED_ATTACK)[0]

    # Cluster coordinator requires delegation for global transitions / rejoin
    assert not check_authorization(NodeRole.CLUSTER_COORDINATOR, Operation.APPROVE_GLOBAL_LEADERSHIP_TRANSITION)[0]
    assert check_authorization(
        NodeRole.CLUSTER_COORDINATOR,
        Operation.APPROVE_GLOBAL_LEADERSHIP_TRANSITION,
        AuthContext(is_delegated=True),
    )[0]


def test_hard_mac_rejection_bypasses_risk_score() -> None:
    rf = RiskFusionEngine(mode="four_term")
    out = rf.assess(prob_attack=0.01, anomaly_score=0.02, behavioral_or_security_risk=0.0, staleness_risk=0.0, mac_verified=False)
    assert out.hard_reject and out.zone == ResponseZone.HARD_REJECT
