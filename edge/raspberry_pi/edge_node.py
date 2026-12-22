#!/usr/bin/env python3
"""Lightweight Raspberry Pi edge-node agent for CISHA-SAGIN 4-node hardware prototype.

Measures inference latency, process CPU time, and RSS memory on-device (or in
--dry-run mode off-device for unit testing and CI verification).
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from dataclasses import asdict, dataclass
from typing import Dict, Optional

from cisha_sagin.models import NodeRole
from cisha_sagin.risk.fusion import RiskFusionEngine
from cisha_sagin.security.messaging import KeyStore, MessageSecurityLayer, SecureMessage


@dataclass
class EdgeMetricsSample:
    node_id: str
    seq: int
    timestamp: float
    inference_latency_ms: float
    process_cpu_ms: float
    max_rss_kb: int
    risk_score: float
    response_zone: str
    authenticated: bool


def measure_memory_kb() -> int:
    """Best-effort RSS reading via optional psutil, falling back to stdlib resource."""
    try:
        import psutil  # type: ignore

        return int(psutil.Process().memory_info().rss / 1024)
    except Exception:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports ru_maxrss in bytes; Linux reports kilobytes.
        return int(rss / 1024) if sys.platform == "darwin" else int(rss)


class EdgeNodeAgent:
    """Signs telemetry envelopes and computes local risk + resource metrics."""

    def __init__(
        self,
        node_id: str,
        role: NodeRole = NodeRole.REGULAR_UAV,
        auth_mode: str = "hmac_sha256",
        shared_key: Optional[bytes] = None,
    ) -> None:
        self.node_id = node_id
        self.role = role
        self.seq = 0
        self.key_store = KeyStore()
        self.key_store.provision(node_id, role, key=shared_key)
        self.sec = MessageSecurityLayer(self.key_store, auth_mode=auth_mode)
        self.risk_engine = RiskFusionEngine(mode="four_term")

    def process_window(
        self,
        prob_attack: float,
        anomaly_score: float,
        security_evidence: float = 0.0,
        staleness_risk: float = 0.05,
        destination_id: str = "cmd-1",
        timestamp: Optional[float] = None,
    ) -> tuple[SecureMessage, EdgeMetricsSample]:
        ts = time.time() if timestamp is None else timestamp
        self.seq += 1

        cpu_start = time.process_time()
        wall_start = time.perf_counter()

        assessment = self.risk_engine.assess(
            prob_attack=prob_attack,
            anomaly_score=anomaly_score,
            behavioral_or_security_risk=security_evidence,
            staleness_risk=staleness_risk,
            mac_verified=True,
        )
        msg = self.sec.sign(
            sender_id=self.node_id,
            destination_id=destination_id,
            msg_type="edge_telemetry",
            sequence_number=self.seq,
            timestamp=ts,
            payload={
                "risk_score": round(assessment.score, 6),
                "zone": assessment.zone.value,
                "prob_attack": prob_attack,
                "anomaly_score": anomaly_score,
            },
        )
        wall_ms = (time.perf_counter() - wall_start) * 1000.0
        cpu_ms = (time.process_time() - cpu_start) * 1000.0

        sample = EdgeMetricsSample(
            node_id=self.node_id,
            seq=self.seq,
            timestamp=ts,
            inference_latency_ms=round(wall_ms, 4),
            process_cpu_ms=round(cpu_ms, 4),
            max_rss_kb=measure_memory_kb(),
            risk_score=round(assessment.score, 6),
            response_zone=assessment.zone.value,
            authenticated=True,
        )
        return msg, sample


def main() -> int:
    parser = argparse.ArgumentParser(description="CISHA-SAGIN Raspberry Pi edge agent.")
    parser.add_argument("--node-id", default="pi-uav-1")
    parser.add_argument("--role", default="regular_uav")
    parser.add_argument("--windows", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true", help="Run synthetic telemetry windows locally.")
    args = parser.parse_args()

    agent = EdgeNodeAgent(node_id=args.node_id, role=NodeRole(args.role))
    demo_inputs = [
        (0.05, 0.15, 0.0, 0.05),
        (0.15, 0.45, 0.0, 0.10),
        (0.92, 0.65, 0.85, 0.10),
    ]
    for i in range(args.windows):
        p, s, e, f = demo_inputs[i % len(demo_inputs)]
        _msg, sample = agent.process_window(p, s, e, f)
        print(json.dumps(asdict(sample)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
