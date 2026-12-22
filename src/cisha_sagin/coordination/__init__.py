"""Hierarchical commander failover and state consistency (Section IV-C, Eq. 4-7)."""

from __future__ import annotations

from cisha_sagin.coordination.failover import (
    CommanderCandidate,
    CommanderFailoverManager,
    FailoverDecision,
    VerifiedState,
    latency_score,
    successor_score,
)

__all__ = [
    "CommanderCandidate",
    "CommanderFailoverManager",
    "FailoverDecision",
    "VerifiedState",
    "latency_score",
    "successor_score",
]
