"""Independent safety shield (Requirement R7) and deterministic baseline (E4).

The safety shield operates independently from the learned PPO policy and enforces
mandatory identity, epoch, authorization, persistence, alternative-route, delivery
verification, and battery/mission constraints before ANY action executes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from cisha_sagin.models import NodeRole
from cisha_sagin.recovery.env import RecoveryAction
from cisha_sagin.security.rbac import AuthContext, Operation, check_authorization


@dataclass
class SafetyContext:
    """Independent runtime state checked by the safety shield before execution."""

    actor_role: NodeRole
    message_epoch: int
    current_epoch: int
    risk_score: float
    anomaly_score: float
    persistence_windows: int
    required_persistence: int
    alt_route_exists: bool
    delivery_verified: bool
    battery_percent: float
    min_battery_percent: float = 15.0
    is_last_critical_link: bool = False
    is_authorized: bool = True
    is_delegated: bool = False
    within_scope: bool = True
    policy_satisfied: bool = True
    mac_verified: bool = True


@dataclass
class ShieldDecision:
    """Result of independent safety validation."""

    approved: bool
    executed_action: RecoveryAction
    original_action: RecoveryAction
    blocked_reason: Optional[str] = None
    escalate_incident: bool = False


class SafetyShield:
    """Deterministic constraint checker that PPO cannot bypass (R7)."""

    def __init__(
        self,
        risk_threshold: float = 0.65,
        required_persistence: int = 3,
        min_battery_percent: float = 15.0,
    ) -> None:
        self.risk_threshold = risk_threshold
        self.required_persistence = required_persistence
        self.min_battery_percent = min_battery_percent
        self.blocked_count = 0
        self.checked_count = 0

    def validate(self, proposed: RecoveryAction, ctx: SafetyContext) -> ShieldDecision:
        self.checked_count += 1

        # Hard security invariant: failed MAC/auth cannot be overridden
        if not ctx.mac_verified:
            self.blocked_count += 1
            return ShieldDecision(
                approved=False,
                executed_action=RecoveryAction.REQUEST_CONFIRMATION,
                original_action=proposed,
                blocked_reason="MAC/authentication failed: hard security rejection",
                escalate_incident=True,
            )

        # Epoch check for global control actions
        if proposed in (RecoveryAction.REROUTE, RecoveryAction.QUARANTINE_NODE):
            if ctx.message_epoch < ctx.current_epoch:
                self.blocked_count += 1
                return ShieldDecision(
                    approved=False,
                    executed_action=RecoveryAction.NO_OP,
                    original_action=proposed,
                    blocked_reason=f"stale leadership epoch ({ctx.message_epoch} < {ctx.current_epoch})",
                    escalate_incident=True,
                )

        # Quarantine invariants (Algorithm 1 + RBAC + safety-critical link check)
        if proposed == RecoveryAction.QUARANTINE_NODE:
            auth_ctx = AuthContext(
                is_authorized=ctx.is_authorized,
                is_delegated=ctx.is_delegated,
                within_scope=ctx.within_scope,
                policy_satisfied=ctx.policy_satisfied,
            )
            allowed, rbac_msg = check_authorization(ctx.actor_role, Operation.ENFORCE_QUARANTINE, auth_ctx)
            if not allowed:
                self.blocked_count += 1
                return ShieldDecision(
                    approved=False,
                    executed_action=RecoveryAction.REQUEST_CONFIRMATION,
                    original_action=proposed,
                    blocked_reason=f"RBAC denied quarantine: {rbac_msg}",
                    escalate_incident=True,
                )
            if ctx.risk_score < self.risk_threshold:
                self.blocked_count += 1
                return ShieldDecision(
                    approved=False,
                    executed_action=RecoveryAction.ENHANCED_MONITOR,
                    original_action=proposed,
                    blocked_reason=f"risk {ctx.risk_score:.3f} < threshold {self.risk_threshold:.3f}",
                    escalate_incident=False,
                )
            if ctx.persistence_windows < max(ctx.required_persistence, self.required_persistence):
                self.blocked_count += 1
                return ShieldDecision(
                    approved=False,
                    executed_action=RecoveryAction.ENHANCED_MONITOR,
                    original_action=proposed,
                    blocked_reason=(
                        f"insufficient risk persistence ({ctx.persistence_windows} < {self.required_persistence})"
                    ),
                    escalate_incident=False,
                )
            if ctx.is_last_critical_link or not ctx.alt_route_exists:
                self.blocked_count += 1
                return ShieldDecision(
                    approved=False,
                    executed_action=RecoveryAction.REQUEST_CONFIRMATION,
                    original_action=proposed,
                    blocked_reason="no feasible alternative trusted route (connectivity preserved)",
                    escalate_incident=True,
                )
            if not ctx.delivery_verified:
                self.blocked_count += 1
                return ShieldDecision(
                    approved=False,
                    executed_action=RecoveryAction.REROUTE,
                    original_action=proposed,
                    blocked_reason="end-to-end delivery over alternative route not yet verified",
                    escalate_incident=True,
                )

        # Reroute invariants
        if proposed == RecoveryAction.REROUTE:
            auth_ctx = AuthContext(
                is_delegated=ctx.is_delegated,
                safety_checked=True,
            )
            allowed, rbac_msg = check_authorization(
                ctx.actor_role, Operation.EXECUTE_GLOBAL_ROUTING_CHANGES, auth_ctx
            )
            if not allowed:
                self.blocked_count += 1
                return ShieldDecision(
                    approved=False,
                    executed_action=RecoveryAction.ENHANCED_MONITOR,
                    original_action=proposed,
                    blocked_reason=f"RBAC denied reroute: {rbac_msg}",
                    escalate_incident=True,
                )
            if not ctx.alt_route_exists:
                self.blocked_count += 1
                return ShieldDecision(
                    approved=False,
                    executed_action=RecoveryAction.REQUEST_CONFIRMATION,
                    original_action=proposed,
                    blocked_reason="no feasible alternative route for rerouting",
                    escalate_incident=True,
                )
            if ctx.battery_percent < max(ctx.min_battery_percent, self.min_battery_percent):
                self.blocked_count += 1
                return ShieldDecision(
                    approved=False,
                    executed_action=RecoveryAction.RATE_LIMIT,
                    original_action=proposed,
                    blocked_reason=(
                        f"battery {ctx.battery_percent:.1f}% below safety reserve {self.min_battery_percent:.1f}%"
                    ),
                    escalate_incident=True,
                )

        return ShieldDecision(
            approved=True,
            executed_action=proposed,
            original_action=proposed,
            blocked_reason=None,
            escalate_incident=False,
        )


class DeterministicRecoveryPolicy:
    """Rule-based reference policy used in E4 (isolating PPO's added value in E5)."""

    def __init__(
        self,
        tau_low: float = 0.35,
        tau_high: float = 0.65,
        persistence_target: int = 3,
    ) -> None:
        self.tau_low = tau_low
        self.tau_high = tau_high
        self.persistence_target = persistence_target

    def act(self, obs) -> RecoveryAction:
        risk, anomaly, persistence_norm, alt_route, route_verified, _battery, congestion_cue = obs
        persistence = persistence_norm * self.persistence_target
        if risk >= self.tau_high:
            if alt_route < 0.5:
                return RecoveryAction.REQUEST_CONFIRMATION
            if route_verified < 0.5:
                return RecoveryAction.REROUTE
            if persistence >= self.persistence_target:
                return RecoveryAction.QUARANTINE_NODE
            return RecoveryAction.ENHANCED_MONITOR
        if risk >= self.tau_low or (anomaly >= 0.72 and congestion_cue < 0.5):
            return RecoveryAction.REQUEST_CONFIRMATION if anomaly >= 0.72 else RecoveryAction.ENHANCED_MONITOR
        if congestion_cue >= 0.5:
            return RecoveryAction.ENHANCED_MONITOR
        return RecoveryAction.NO_OP
