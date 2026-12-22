"""Hierarchical commander failover & state consistency (Section IV-C, Eq. 4-7)."""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


def latency_score(tau_sec: float, tau_max_sec: float = 2.0) -> float:
    """Eq. 6: L_i = max(0, 1 - tau_i / tau_max)."""
    if tau_max_sec <= 0.0:
        raise ValueError("tau_max_sec must be positive.")
    return float(max(0.0, 1.0 - (tau_sec / tau_max_sec)))


def successor_score(
    trust: float,
    consistency: float,
    connectivity: float,
    tau_sec: float,
    resources: float,
    tau_max_sec: float = 2.0,
    weights: Optional[Dict[str, float]] = None,
) -> Tuple[float, float]:
    """Eq. 4-6: return (S_i, L_i) using validated non-negative weights summing to 1."""
    w = weights or {
        "trust": 0.30,
        "consistency": 0.25,
        "connectivity": 0.20,
        "latency": 0.15,
        "resources": 0.10,
    }
    if any(v < 0.0 for v in w.values()):
        raise ValueError(f"Failover weights must be non-negative: {w}")
    total = sum(w.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Failover weights must sum to 1.0, got {total:.6f}")

    l_i = latency_score(tau_sec, tau_max_sec=tau_max_sec)
    s_i = (
        w["trust"] * trust
        + w["consistency"] * consistency
        + w["connectivity"] * connectivity
        + w["latency"] * l_i
        + w["resources"] * resources
    )
    return float(s_i), l_i


@dataclass
class VerifiedState:
    """Integrity-protected leadership state transferred before successor activation."""

    leadership_epoch: int
    version: int
    node_trust_records: Dict[str, float]
    active_incidents: List[str]
    routing_version: int
    approved_model_version: str
    integrity_tag: str = ""

    def compute_tag(self, state_key: bytes) -> str:
        body = {
            "leadership_epoch": self.leadership_epoch,
            "version": self.version,
            "node_trust_records": self.node_trust_records,
            "active_incidents": self.active_incidents,
            "routing_version": self.routing_version,
            "approved_model_version": self.approved_model_version,
        }
        raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hmac.new(state_key, raw, hashlib.sha256).hexdigest()

    def seal(self, state_key: bytes) -> "VerifiedState":
        self.integrity_tag = self.compute_tag(state_key)
        return self

    def verify(self, state_key: bytes) -> bool:
        if not self.integrity_tag:
            return False
        expected = self.compute_tag(state_key)
        return hmac.compare_digest(expected, self.integrity_tag)


@dataclass
class CommanderCandidate:
    """Candidate successor evaluated during commander failover."""

    node_id: str
    identity_valid: bool
    authorized: bool
    quarantined: bool
    state_age_sec: float
    reachable_required_components: bool
    trust: float
    consistency: float
    connectivity: float
    takeover_time_sec: float
    resources: float
    hierarchy_priority: int = 1  # Lower value = higher preference (tie-breaker only!)
    partition_has_quorum: bool = True


@dataclass
class FailoverDecision:
    """Outcome of a commander failover election."""

    selected_id: Optional[str]
    new_epoch: int
    fallback_mode: bool
    selected_score: Optional[float]
    scores: Dict[str, float] = field(default_factory=dict)
    rejected: Dict[str, str] = field(default_factory=dict)
    reason: str = ""


class CommanderFailoverManager:
    """Manages mandatory eligibility checks, Eq. 4-7 ranking, epoch advance, and quorum guard."""

    def __init__(
        self,
        current_leader: str,
        current_epoch: int = 1,
        tau_max_sec: float = 2.0,
        max_state_age_sec: float = 5.0,
        tie_epsilon: float = 1e-6,
        weights: Optional[Dict[str, float]] = None,
        state_key: bytes | None = None,
    ) -> None:
        self.current_leader = current_leader
        self.current_epoch = current_epoch
        self.tau_max_sec = tau_max_sec
        self.max_state_age_sec = max_state_age_sec
        self.tie_epsilon = tie_epsilon
        self.weights = weights or {
            "trust": 0.30,
            "consistency": 0.25,
            "connectivity": 0.20,
            "latency": 0.15,
            "resources": 0.10,
        }
        self._state_key = state_key or b"cisha-sagin-default-state-key-01"
        self.last_state_version = 0
        self.fallback_mode = False

    def validate_transferred_state(self, state: VerifiedState) -> Tuple[bool, str]:
        """Reject tampered, missing, or conflicting state updates before accepting leadership."""
        if not state.verify(self._state_key):
            return False, "transferred state failed integrity verification"
        if state.leadership_epoch < self.current_epoch:
            return False, f"stale state epoch ({state.leadership_epoch} < {self.current_epoch})"
        if state.version < self.last_state_version:
            return False, f"conflicting older state version ({state.version} < {self.last_state_version})"
        return True, "state verified"

    def elect_successor(
        self,
        candidates: List[CommanderCandidate],
        transferred_state: Optional[VerifiedState] = None,
    ) -> FailoverDecision:
        """Select optimal eligible successor (Eq. 7) or enter safe fallback mode."""
        if transferred_state is not None:
            ok, msg = self.validate_transferred_state(transferred_state)
            if not ok:
                self.fallback_mode = True
                return FailoverDecision(
                    selected_id=None,
                    new_epoch=self.current_epoch,
                    fallback_mode=True,
                    selected_score=None,
                    reason=f"fallback mode: {msg}",
                )

        rejected: Dict[str, str] = {}
        eligible: List[Tuple[float, int, CommanderCandidate]] = []
        scores: Dict[str, float] = {}

        for cand in candidates:
            if not cand.identity_valid:
                rejected[cand.node_id] = "invalid identity"
                continue
            if not cand.authorized:
                rejected[cand.node_id] = "not authorized"
                continue
            if cand.quarantined:
                rejected[cand.node_id] = "quarantined"
                continue
            if cand.state_age_sec > self.max_state_age_sec:
                rejected[cand.node_id] = f"stale verified state ({cand.state_age_sec:.2f}s)"
                continue
            if not cand.reachable_required_components:
                rejected[cand.node_id] = "cannot reach required network components"
                continue
            if not cand.partition_has_quorum:
                rejected[cand.node_id] = "partition lacks quorum (split-brain guard)"
                continue
            if cand.takeover_time_sec > self.tau_max_sec:
                rejected[cand.node_id] = (
                    f"takeover time {cand.takeover_time_sec:.2f}s > tau_max {self.tau_max_sec:.2f}s"
                )
                continue

            s_i, _ = successor_score(
                trust=cand.trust,
                consistency=cand.consistency,
                connectivity=cand.connectivity,
                tau_sec=cand.takeover_time_sec,
                resources=cand.resources,
                tau_max_sec=self.tau_max_sec,
                weights=self.weights,
            )
            scores[cand.node_id] = round(s_i, 6)
            eligible.append((s_i, cand.hierarchy_priority, cand))

        if not eligible:
            self.fallback_mode = True
            return FailoverDecision(
                selected_id=None,
                new_epoch=self.current_epoch,
                fallback_mode=True,
                selected_score=None,
                scores=scores,
                rejected=rejected,
                reason="fallback mode: no eligible successor met security checks and deadline",
            )

        best_score = max(item[0] for item in eligible)
        top_tied = [item for item in eligible if abs(item[0] - best_score) <= self.tie_epsilon]
        # Hierarchical priority breaks ties ONLY among equivalent scores
        top_tied.sort(key=lambda item: (item[1], item[2].node_id))
        win_score, _, winner = top_tied[0]

        self.current_leader = winner.node_id
        self.current_epoch += 1
        self.fallback_mode = False
        if transferred_state is not None:
            self.last_state_version = transferred_state.version

        return FailoverDecision(
            selected_id=winner.node_id,
            new_epoch=self.current_epoch,
            fallback_mode=False,
            selected_score=round(win_score, 6),
            scores=scores,
            rejected=rejected,
            reason=f"elected {winner.node_id} for epoch {self.current_epoch}",
        )
