#!/usr/bin/env python3
"""End-to-end interactive lifecycle demo of CISHA-SAGIN (no external services needed)."""

from __future__ import annotations

from cisha_sagin.coordination.failover import (
    CommanderCandidate,
    CommanderFailoverManager,
    VerifiedState,
)
from cisha_sagin.models import LinkState, NetworkGraph, NodeRole, NodeState
from cisha_sagin.recovery.healing import DeviceRecoveryCheck, VerifyBeforeIsolateHealer
from cisha_sagin.recovery.safety_shield import SafetyContext, SafetyShield
from cisha_sagin.recovery.env import RecoveryAction
from cisha_sagin.risk.digital_twin import DigitalTwin
from cisha_sagin.risk.fusion import RiskFusionEngine
from cisha_sagin.security.messaging import KeyStore, MessageSecurityLayer
from cisha_sagin.security.rbac import AuthContext, Operation


def build_demo_graph() -> NetworkGraph:
    g = NetworkGraph(timestamp=10.0)
    g.add_node(NodeState("gs-1", NodeRole.GROUND_STATION, hierarchy_level=0, trust=1.0, last_telemetry_ts=10.0))
    g.add_node(NodeState("cmd-1", NodeRole.COMMANDER, hierarchy_level=0, trust=0.95, last_telemetry_ts=10.0))
    g.add_node(NodeState("coord-a", NodeRole.CLUSTER_COORDINATOR, hierarchy_level=1, trust=0.90, last_telemetry_ts=10.0))
    g.add_node(NodeState("uav-1", NodeRole.REGULAR_UAV, hierarchy_level=2, trust=0.88, last_telemetry_ts=10.0))
    g.add_node(NodeState("uav-2", NodeRole.REGULAR_UAV, hierarchy_level=2, trust=0.85, last_telemetry_ts=10.0))
    g.add_node(NodeState("uav-3", NodeRole.REGULAR_UAV, hierarchy_level=2, trust=0.91, last_telemetry_ts=10.0))

    g.add_link(LinkState("uav-1", "uav-2", delay_ms=18.0, packet_loss=0.02, energy_cost=0.10, trust=0.86))
    g.add_link(LinkState("uav-2", "gs-1", delay_ms=20.0, packet_loss=0.02, energy_cost=0.12, trust=0.90))
    g.add_link(LinkState("uav-1", "uav-3", delay_ms=24.0, packet_loss=0.01, energy_cost=0.14, trust=0.92))
    g.add_link(LinkState("uav-3", "coord-a", delay_ms=20.0, packet_loss=0.01, energy_cost=0.11, trust=0.91))
    g.add_link(LinkState("coord-a", "gs-1", delay_ms=16.0, packet_loss=0.01, energy_cost=0.09, trust=0.95))
    return g


def main() -> int:
    print("=== CISHA-SAGIN End-to-End Lifecycle Demo (Synthetic) ===\n")

    # 1. Authenticated messaging + replay + spoofing hard rejection
    ks = KeyStore()
    for nid, role in (
        ("uav-1", NodeRole.REGULAR_UAV),
        ("uav-2", NodeRole.REGULAR_UAV),
        ("coord-a", NodeRole.CLUSTER_COORDINATOR),
        ("cmd-1", NodeRole.COMMANDER),
    ):
        ks.provision(nid, role)
    sec = MessageSecurityLayer(ks, auth_mode="hmac_sha256", max_clock_skew_sec=5.0, current_epoch=1)

    m1 = sec.sign("uav-1", "cmd-1", "telemetry", sequence_number=1, timestamp=10.0, payload={"latency": 28.0})
    r1 = sec.verify(m1, now_ts=10.5, operation=Operation.SUBMIT_TELEMETRY)
    print(f"[1] Valid HMAC telemetry: accepted={r1.accepted} ({r1.reason})")

    r_replay = sec.verify(m1, now_ts=10.6, operation=Operation.SUBMIT_TELEMETRY)
    print(f"[2] Replayed message:     accepted={r_replay.accepted}, hard_reject={r_replay.hard_reject} ({r_replay.reason})")

    m_bad = sec.sign("uav-1", "cmd-1", "telemetry", sequence_number=2, timestamp=10.8, payload={"latency": 25.0})
    m_bad.payload["latency"] = 999.0  # Tamper payload after signing
    r_tamper = sec.verify(m_bad, now_ts=10.9, operation=Operation.SUBMIT_TELEMETRY)
    print(f"[3] Tampered payload:     accepted={r_tamper.accepted}, hard_reject={r_tamper.hard_reject} ({r_tamper.reason})")

    m_unauth = sec.sign("uav-1", "cmd-1", "model_update", sequence_number=3, timestamp=11.0, payload={"v": "2.0"})
    r_rbac = sec.verify(m_unauth, now_ts=11.1, operation=Operation.APPROVE_PRODUCTION_MODEL_UPDATE)
    print(f"[4] Unauthorized RBAC:    accepted={r_rbac.accepted}, hard_reject={r_rbac.hard_reject} ({r_rbac.reason})\n")

    # 2. Risk fusion: benign congestion vs known attack vs hard MAC reject
    rf = RiskFusionEngine(mode="four_term")
    cong = rf.assess(prob_attack=0.15, anomaly_score=0.45, behavioral_or_security_risk=0.0, staleness_risk=0.10)
    atk = rf.assess(prob_attack=0.95, anomaly_score=0.60, behavioral_or_security_risk=1.0, staleness_risk=0.10)
    hard = rf.assess(prob_attack=0.05, anomaly_score=0.10, mac_verified=False)
    print(f"[5] Risk (congestion):    R={cong.score:.3f} -> {cong.zone.value}")
    print(f"[6] Risk (known attack):  R={atk.score:.3f} -> {atk.zone.value}")
    print(f"[7] Risk (failed MAC):    zone={hard.zone.value} (bypasses R completely)\n")

    # 3. Digital Twin + Verify-Before-Isolate (Algorithm 1)
    twin = DigitalTwin(build_demo_graph(), min_node_trust=0.50)
    healer = VerifyBeforeIsolateHealer(twin, risk_threshold=0.65, persistence_windows=3)
    for step_t in (11.0, 12.0, 13.0):
        out = healer.step(step_t, suspect_node="uav-2", source="uav-1", destination="gs-1", risk_score=atk.score)
        route_str = " -> ".join(out.selected_route.path) if out.selected_route else "none"
        print(f"[8] Healing t={step_t:.0f}s: status={out.status.value}, decision='{out.quarantine_decision}', route={route_str}")

    # 4. Independent safety shield blocking premature quarantine
    shield = SafetyShield(risk_threshold=0.65, required_persistence=3)
    premature_ctx = SafetyContext(
        actor_role=NodeRole.COMMANDER,
        message_epoch=1,
        current_epoch=1,
        risk_score=0.80,
        anomaly_score=0.75,
        persistence_windows=1,
        required_persistence=3,
        alt_route_exists=True,
        delivery_verified=False,
        battery_percent=65.0,
    )
    dec = shield.validate(RecoveryAction.QUARANTINE_NODE, premature_ctx)
    print(f"\n[9] Safety shield check:  approved={dec.approved}, executed={dec.executed_action.name} ({dec.blocked_reason})")

    # 5. Separated device recovery (restricted rejoin)
    ok_rejoin, rejoin_msg = healer.authorize_device_rejoin(
        "uav-2",
        NodeRole.COMMANDER,
        DeviceRecoveryCheck(True, True, True, True),
    )
    print(f"[10] Device recovery:     ok={ok_rejoin} ({rejoin_msg}, restricted={twin.graph.nodes['uav-2'].restricted_rejoin})")

    # 6. Commander failover with verified state transfer (Eq. 4-7)
    state_key = b"demo-state-integrity-key-0000123"
    mgr = CommanderFailoverManager("cmd-1", current_epoch=1, tau_max_sec=2.0, state_key=state_key)
    vstate = VerifiedState(
        leadership_epoch=1,
        version=2,
        node_trust_records={nid: n.trust for nid, n in twin.graph.nodes.items()},
        active_incidents=["uav-2-recovered"],
        routing_version=4,
        approved_model_version="v1.0.0",
    ).seal(state_key)
    candidates = [
        CommanderCandidate("cand-A", True, True, False, 0.5, True, 0.9, 0.8, 0.7, 0.5, 0.6, hierarchy_priority=2),
        CommanderCandidate("cand-B", True, True, False, 0.5, True, 0.7, 0.9, 0.9, 1.0, 0.8, hierarchy_priority=1),
        CommanderCandidate("cand-C", True, True, False, 0.5, True, 0.95, 0.95, 0.95, 2.4, 0.9, hierarchy_priority=0),
    ]
    failover = mgr.elect_successor(candidates, transferred_state=vstate)
    print(
        f"[11] Commander failover:  elected={failover.selected_id}, new_epoch={failover.new_epoch}, "
        f"score={failover.selected_score}, rejected={failover.rejected}"
    )

    print(f"\nSecurity stats: {sec.stats}")
    print(f"Incident reports emitted (R9): {len(healer.incident_reports)}")
    print("=== Demo completed cleanly ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
