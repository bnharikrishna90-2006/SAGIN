"""Core domain models for CISHA-SAGIN (Section III-A, Eq. 1-3, Table I)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class NodeRole(str, Enum):
    """Operational roles matching Table IV."""

    REGULAR_UAV = "regular_uav"
    CLUSTER_COORDINATOR = "cluster_coordinator"
    COMMANDER = "commander"
    MODEL_UPDATE_AUTHORITY = "model_update_authority"
    GROUND_STATION = "ground_station"


class HealingStatus(str, Enum):
    """Algorithm 1 verify-before-isolate statuses."""

    NORMAL = "Normal"
    RECOVERY_PENDING = "Recovery Pending"
    NETWORK_HEALED = "Network Healed"
    RECOVERY_FAILED = "Recovery Failed"
    HARD_REJECTED = "Hard Security Rejected"


class ResponseZone(str, Enum):
    """Risk-fusion response policy zones (Eq. 19)."""

    NORMAL_MONITORING = "normal_monitoring"
    ENHANCED_MONITORING = "enhanced_monitoring"
    CONTAINMENT_ASSESSMENT = "containment_assessment"
    HARD_REJECT = "hard_reject"


@dataclass
class NodeState:
    """State of a node v in V_t (ground station, commander, coordinator, UAV, satellite)."""

    node_id: str
    role: NodeRole
    hierarchy_level: int = 2  # 0=ground/root, 1=cluster coord, 2=intermediate/leaf
    trust: float = 0.9
    battery: float = 100.0
    cpu_load: float = 0.2
    quarantined: bool = False
    restricted_rejoin: bool = False
    credentials_valid: bool = True
    last_telemetry_ts: float = 0.0
    last_verified_state_ts: float = 0.0
    state_consistency: float = 1.0
    connectivity_score: float = 1.0
    estimated_takeover_sec: float = 0.5
    metadata: Dict[str, str] = field(default_factory=dict)


@dataclass
class LinkState:
    """State of a directed/undirected communication link (i, j) in E_t."""

    src: str
    dst: str
    quality: float = 0.9  # [0, 1]
    delay_ms: float = 20.0
    packet_loss: float = 0.02  # [0, 1]
    energy_cost: float = 0.1  # normalized [0, 1]
    trust: float = 0.9  # [0, 1]
    available: bool = True


@dataclass
class NetworkGraph:
    """Dynamic SAGIN communication graph G_t = (V_t, E_t) (Eq. 1)."""

    timestamp: float
    nodes: Dict[str, NodeState] = field(default_factory=dict)
    links: Dict[Tuple[str, str], LinkState] = field(default_factory=dict)

    def add_node(self, node: NodeState) -> None:
        self.nodes[node.node_id] = node

    def add_link(self, link: LinkState, bidirectional: bool = True) -> None:
        self.links[(link.src, link.dst)] = link
        if bidirectional:
            rev = LinkState(
                src=link.dst,
                dst=link.src,
                quality=link.quality,
                delay_ms=link.delay_ms,
                packet_loss=link.packet_loss,
                energy_cost=link.energy_cost,
                trust=link.trust,
                available=link.available,
            )
            self.links[(rev.src, rev.dst)] = rev

    def neighbors(self, node_id: str, exclude: Optional[set[str]] = None) -> List[str]:
        excluded = exclude or set()
        result: List[str] = []
        for (src, dst), link in self.links.items():
            if src == node_id and link.available and dst in self.nodes and dst not in excluded:
                result.append(dst)
        return sorted(result)


@dataclass
class SecurityEvent:
    """Structured security rejection or audit event."""

    timestamp: float
    sender_id: str
    destination_id: str
    msg_id: str
    reason: str
    severity: str = "high"  # low, medium, high, critical
    hard_reject: bool = False
    details: Dict[str, str] = field(default_factory=dict)


@dataclass
class TelemetryRecord:
    """Single telemetry observation aligned with Section V-A candidate schema."""

    source: str
    target: str
    timestamp: float
    packetcount: float
    latency: float
    throughput: float
    packetlossrate: float
    hopcount: float
    rssi: float
    battery: float
    attack: int = 0
    anomaly: int = 0
    scenario_id: str = "default"
    attack_family: str = "benign"
