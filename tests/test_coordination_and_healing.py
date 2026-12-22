"""Tests for commander failover, digital twin, Algorithm 1, and safety shield (R7-R9)."""

from __future__ import annotations

from cisha_sagin.coordination.failover import (
    CommanderCandidate,
    CommanderFailoverManager,
    VerifiedState,
)
from cisha_sagin.models import HealingStatus, LinkState, NetworkGraph, NodeRole, NodeState
from cisha_sagin.recovery.env import RecoveryAction
from cisha_sagin.recovery.healing import DeviceRecoveryCheck, VerifyBeforeIsolateHealer
from cisha_sagin.recovery.safety_shield import SafetyContext, SafetyShield
from cisha_sagin.risk.digital_twin import DigitalTwin


def _build_graph() -> NetworkGraph:
    g = NetworkGraph(timestamp=10.0)
    g.add_node(NodeState("uav-1", NodeRole.REGULAR_UAV, trust=0.9, last_telemetry_ts=10.0))
    g.add_node(NodeState("uav-2", NodeRole.REGULAR_UAV, trust=0.9, last_telemetry_ts=10.0))
    g.add_node(NodeState("uav-3", NodeRole.REGULAR_UAV, trust=0.9, last_telemetry_ts=10.0))
    g.add_node(NodeState("gs-1", NodeRole.GROUND_STATION, trust=1.0, last_telemetry_ts=10.0))
    g.add_link(LinkState("uav-1", "uav-2", delay_ms=15, packet_loss=0.02, energy_cost=0.1, trust=0.9))
    g.add_link(LinkState("uav-2", "gs-1", delay_ms=15, packet_loss=0.02, energy_cost=0.1, trust=0.9))
    g.add_link(LinkState("uav-1", "uav-3", delay_ms=20, packet_loss=0.01, energy_cost=0.1, trust=0.9))
    g.add_link(LinkState("uav-3", "gs-1", delay_ms=20, packet_loss=0.01, energy_cost=0.1, trust=0.9))
    return g


def test_failover_selects_best_eligible_and_guards_split_brain() -> None:
    key = b"state-key-0123456789012345678901"
    mgr = CommanderFailoverManager("cmd-1", current_epoch=1, tau_max_sec=2.0, state_key=key)
    state = VerifiedState(1, 3, {"uav-1": 0.9}, [], 2, "v1.0").seal(key)
    candidates = [
        CommanderCandidate("A", True, True, False, 0.5, True, 0.9, 0.8, 0.7, 0.5, 0.6, hierarchy_priority=3),
        CommanderCandidate("B", True, True, False, 0.5, True, 0.7, 0.9, 0.9, 1.0, 0.8, hierarchy_priority=1),
        CommanderCandidate("C", True, True, False, 0.5, True, 0.99, 0.99, 0.99, 2.4, 0.99, hierarchy_priority=0),
        CommanderCandidate("D", True, True, False, 0.5, True, 0.99, 0.99, 0.99, 0.2, 0.99, partition_has_quorum=False),
    ]
    decision = mgr.elect_successor(candidates, transferred_state=state)
    assert decision.selected_id == "A" and decision.new_epoch == 2 and not decision.fallback_mode
    assert "C" in decision.rejected and "D" in decision.rejected

    # Tampered state triggers safe fallback mode
    tampered = VerifiedState(2, 4, {"uav-1": 0.1}, [], 2, "v1.0", integrity_tag="deadbeef")
    fb = mgr.elect_successor(candidates, transferred_state=tampered)
    assert fb.fallback_mode and fb.selected_id is None


def test_digital_twin_rejects_unverified_and_marks_stale() -> None:
    twin = DigitalTwin(_build_graph(), max_stale_seconds=5.0)
    assert not twin.update_node_telemetry("uav-1", 11.0, source_verified=False, battery=50.0)[0]
    assert not twin.update_node_telemetry("uav-1", 11.0, source_verified=True, battery=150.0)[0]
    stale = twin.refresh_freshness(now_ts=20.0)
    assert "uav-1" in stale
    assert twin.staleness_risk("uav-1", now_ts=20.0) == 1.0


def test_algorithm_1_verify_before_isolate_and_device_recovery() -> None:
    twin = DigitalTwin(_build_graph(), min_node_trust=0.5)
    healer = VerifyBeforeIsolateHealer(twin, risk_threshold=0.65, persistence_windows=3)

    # First two windows: no quarantine (persistence < h)
    o1 = healer.step(11.0, "uav-2", "uav-1", "gs-1", risk_score=0.80)
    o2 = healer.step(12.0, "uav-2", "uav-1", "gs-1", risk_score=0.80)
    assert o1.status == HealingStatus.NORMAL and o2.status == HealingStatus.NORMAL
    assert not twin.graph.nodes["uav-2"].quarantined

    # Third window: verified alternate route -> quarantine suspect & emit report (R8, R9)
    o3 = healer.step(13.0, "uav-2", "uav-1", "gs-1", risk_score=0.80)
    assert o3.status == HealingStatus.NETWORK_HEALED
    assert o3.selected_route is not None and o3.selected_route.path == ["uav-1", "uav-3", "gs-1"]
    assert twin.graph.nodes["uav-2"].quarantined
    assert len(healer.incident_reports) == 1

    # Rejoin rejected if checklist incomplete or unauthorized
    assert not healer.authorize_device_rejoin("uav-2", NodeRole.COMMANDER, DeviceRecoveryCheck(True, True, False, True))[0]
    assert not healer.authorize_device_rejoin("uav-2", NodeRole.REGULAR_UAV, DeviceRecoveryCheck(True, True, True, True))[0]
    # Rejoin succeeds with restricted privileges
    assert healer.authorize_device_rejoin("uav-2", NodeRole.COMMANDER, DeviceRecoveryCheck(True, True, True, True))[0]
    assert not twin.graph.nodes["uav-2"].quarantined
    assert twin.graph.nodes["uav-2"].restricted_rejoin


def test_algorithm_1_preserves_connectivity_when_no_alt_route() -> None:
    g = NetworkGraph(timestamp=10.0)
    g.add_node(NodeState("uav-1", NodeRole.REGULAR_UAV, trust=0.9, last_telemetry_ts=10.0))
    g.add_node(NodeState("uav-2", NodeRole.REGULAR_UAV, trust=0.9, last_telemetry_ts=10.0))
    g.add_node(NodeState("gs-1", NodeRole.GROUND_STATION, trust=1.0, last_telemetry_ts=10.0))
    g.add_link(LinkState("uav-1", "uav-2", delay_ms=15, packet_loss=0.01, trust=0.9))
    g.add_link(LinkState("uav-2", "gs-1", delay_ms=15, packet_loss=0.01, trust=0.9))

    twin = DigitalTwin(g)
    healer = VerifyBeforeIsolateHealer(twin, risk_threshold=0.65, persistence_windows=1)
    out = healer.step(11.0, "uav-2", "uav-1", "gs-1", risk_score=0.90)
    assert out.status == HealingStatus.RECOVERY_PENDING
    assert out.quarantine_decision == "Request Confirmation"
    assert not g.nodes["uav-2"].quarantined


def test_safety_shield_blocks_unsafe_actions_r7() -> None:
    shield = SafetyShield(risk_threshold=0.65, required_persistence=3, min_battery_percent=15.0)
    # Premature quarantine (no verification)
    ctx = SafetyContext(NodeRole.COMMANDER, 1, 1, 0.85, 0.8, 3, 3, True, False, 60.0)
    dec = shield.validate(RecoveryAction.QUARANTINE_NODE, ctx)
    assert not dec.approved and dec.executed_action == RecoveryAction.REROUTE

    # Low battery reroute blocked
    low_bat = SafetyContext(NodeRole.COMMANDER, 1, 1, 0.85, 0.8, 3, 3, True, False, 8.0)
    dec2 = shield.validate(RecoveryAction.REROUTE, low_bat)
    assert not dec2.approved and dec2.executed_action == RecoveryAction.RATE_LIMIT
