"""Digital-twin-based cyber-risk assessment and trusted route evaluation (Section IV-B)."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from cisha_sagin.models import LinkState, NetworkGraph, NodeState


@dataclass
class RouteAssessment:
    """Risk-aware evaluation of a candidate route excluding quarantined/untrusted nodes."""

    path: List[str]
    feasible: bool
    total_delay_ms: float
    expected_energy_cost: float
    min_node_trust: float
    security_exposure: float
    expected_delivery_ratio: float
    reason: str = "ok"


@dataclass
class DiscrepancyRecord:
    """Tracks differences between twin predictions and observed state."""

    timestamp: float
    node_id: str
    field_name: str
    predicted: float
    observed: float
    delta: float


class DigitalTwin:
    """Virtual SAGIN topology state updated strictly from verified telemetry."""

    def __init__(
        self,
        graph: NetworkGraph,
        max_stale_seconds: float = 10.0,
        min_node_trust: float = 0.50,
    ) -> None:
        self.graph = graph
        self.max_stale_seconds = max_stale_seconds
        self.min_node_trust = min_node_trust
        self.uncertain_nodes: Set[str] = set()
        self.discrepancies: List[DiscrepancyRecord] = []

    def update_node_telemetry(
        self,
        node_id: str,
        timestamp: float,
        source_verified: bool,
        battery: Optional[float] = None,
        trust: Optional[float] = None,
        cpu_load: Optional[float] = None,
    ) -> Tuple[bool, str]:
        """Accept state update ONLY after source verification and basic consistency checks."""
        if not source_verified:
            return False, "rejected: source verification failed"
        node = self.graph.nodes.get(node_id)
        if node is None:
            return False, f"rejected: unknown node {node_id}"
        if timestamp < node.last_telemetry_ts:
            return False, "rejected: stale out-of-order telemetry timestamp"

        if battery is not None:
            if not (0.0 <= battery <= 100.0):
                return False, f"rejected: implausible battery value {battery}"
            delta = abs(battery - node.battery)
            if delta > 25.0:
                self.discrepancies.append(
                    DiscrepancyRecord(timestamp, node_id, "battery", node.battery, battery, delta)
                )
            node.battery = battery

        if trust is not None:
            if not (0.0 <= trust <= 1.0):
                return False, f"rejected: implausible trust value {trust}"
            delta = abs(trust - node.trust)
            if delta > 0.35:
                self.discrepancies.append(
                    DiscrepancyRecord(timestamp, node_id, "trust", node.trust, trust, delta)
                )
            node.trust = trust

        if cpu_load is not None:
            if not (0.0 <= cpu_load <= 1.0):
                return False, f"rejected: implausible cpu_load value {cpu_load}"
            node.cpu_load = cpu_load

        node.last_telemetry_ts = timestamp
        self.uncertain_nodes.discard(node_id)
        return True, "updated"

    def refresh_freshness(self, now_ts: float) -> Set[str]:
        """Mark nodes with stale telemetry as uncertain rather than assuming valid."""
        self.uncertain_nodes.clear()
        for nid, node in self.graph.nodes.items():
            if (now_ts - node.last_telemetry_ts) > self.max_stale_seconds:
                self.uncertain_nodes.add(nid)
        return set(self.uncertain_nodes)

    def staleness_risk(self, node_id: str, now_ts: float) -> float:
        """Normalized staleness risk f_i in [0, 1] for four-term risk fusion (Eq. 18)."""
        node = self.graph.nodes.get(node_id)
        if node is None:
            return 1.0
        age = max(0.0, now_ts - node.last_telemetry_ts)
        return float(min(1.0, age / max(self.max_stale_seconds, 1e-6)))

    def find_best_trusted_route(
        self,
        source: str,
        destination: str,
        excluded_nodes: Optional[Set[str]] = None,
        min_trust: Optional[float] = None,
        max_delay_ms: float = 180.0,
    ) -> RouteAssessment:
        """Dijkstra search minimizing delay + energy + security exposure over trusted nodes."""
        if source not in self.graph.nodes or destination not in self.graph.nodes:
            return RouteAssessment([], False, float("inf"), float("inf"), 0.0, 1.0, 0.0, "unknown endpoint")

        trust_floor = self.min_node_trust if min_trust is None else min_trust
        blocked: Set[str] = set(excluded_nodes or set())
        for nid, node in self.graph.nodes.items():
            if nid in (source, destination):
                continue
            if node.quarantined or node.trust < trust_floor:
                blocked.add(nid)

        if source in blocked or destination in blocked:
            return RouteAssessment([], False, float("inf"), float("inf"), 0.0, 1.0, 0.0, "endpoint blocked")

        # Heap entries: (cost, current_node, path)
        heap: List[Tuple[float, str, List[str]]] = [(0.0, source, [source])]
        best_cost: Dict[str, float] = {source: 0.0}

        while heap:
            cost, curr, path = heapq.heappop(heap)
            if curr == destination:
                return self.evaluate_route(path, blocked=blocked, max_delay_ms=max_delay_ms)
            if cost > best_cost.get(curr, float("inf")):
                continue
            for nxt in self.graph.neighbors(curr, exclude=blocked):
                link: LinkState = self.graph.links[(curr, nxt)]
                nstate: NodeState = self.graph.nodes[nxt]
                if not link.available or link.trust < trust_floor:
                    continue
                edge_weight = (
                    (link.delay_ms / 100.0)
                    + (0.8 * link.energy_cost)
                    + (1.5 * link.packet_loss)
                    + (1.5 * (1.0 - nstate.trust))
                )
                new_cost = cost + edge_weight
                if new_cost < best_cost.get(nxt, float("inf")):
                    best_cost[nxt] = new_cost
                    heapq.heappush(heap, (new_cost, nxt, path + [nxt]))

        return RouteAssessment([], False, float("inf"), float("inf"), 0.0, 1.0, 0.0, "no trusted path")

    def evaluate_route(
        self,
        path: List[str],
        blocked: Optional[Set[str]] = None,
        max_delay_ms: float = 180.0,
    ) -> RouteAssessment:
        if len(path) < 2:
            return RouteAssessment(path, False, float("inf"), float("inf"), 0.0, 1.0, 0.0, "path too short")

        excluded = blocked or set()
        total_delay = 0.0
        total_energy = 0.0
        pdr_prod = 1.0
        min_trust = 1.0

        for idx, nid in enumerate(path):
            node = self.graph.nodes.get(nid)
            if node is None or (nid in excluded and idx not in (0, len(path) - 1)):
                return RouteAssessment(path, False, float("inf"), float("inf"), 0.0, 1.0, 0.0, f"blocked node {nid}")
            min_trust = min(min_trust, node.trust)
            if idx < len(path) - 1:
                link = self.graph.links.get((nid, path[idx + 1]))
                if link is None or not link.available:
                    return RouteAssessment(path, False, float("inf"), float("inf"), 0.0, 1.0, 0.0, "unavailable link")
                total_delay += link.delay_ms
                total_energy += link.energy_cost
                pdr_prod *= max(0.0, 1.0 - link.packet_loss)
                min_trust = min(min_trust, link.trust)

        exposure = float(1.0 - min_trust)
        feasible = total_delay <= max_delay_ms and min_trust >= self.min_node_trust
        reason = "ok" if feasible else (
            f"delay {total_delay:.1f}ms > {max_delay_ms:.1f}ms"
            if total_delay > max_delay_ms
            else f"min_trust {min_trust:.2f} < {self.min_node_trust:.2f}"
        )
        return RouteAssessment(
            path=path,
            feasible=feasible,
            total_delay_ms=round(total_delay, 3),
            expected_energy_cost=round(total_energy, 3),
            min_node_trust=round(min_trust, 4),
            security_exposure=round(exposure, 4),
            expected_delivery_ratio=round(pdr_prod, 4),
            reason=reason,
        )
