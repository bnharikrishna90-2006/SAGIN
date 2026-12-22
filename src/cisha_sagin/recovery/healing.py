"""Algorithm 1 verify-before-isolate self-healing & separated device recovery (Section VI-B)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from cisha_sagin.models import HealingStatus, NodeRole
from cisha_sagin.risk.digital_twin import DigitalTwin, RouteAssessment
from cisha_sagin.security.rbac import AuthContext, Operation, check_authorization


@dataclass
class IncidentReport:
    """Ground-station report emitted for unresolved or high-risk incidents (R9)."""

    timestamp: float
    node_id: str
    risk_score: float
    status: HealingStatus
    summary: str
    route_path: List[str] = field(default_factory=list)


@dataclass
class HealingOutcome:
    """Output tuple (P*, Q, H) of Algorithm 1 plus audit trail."""

    suspect_node: str
    selected_route: Optional[RouteAssessment]
    quarantine_decision: str  # "No Quarantine", "Quarantine suspected UAV", "Request Confirmation", "Hard Reject"
    status: HealingStatus
    incident_report: Optional[IncidentReport] = None
    reason: str = ""


@dataclass
class DeviceRecoveryCheck:
    """Checklist required before a quarantined node may rejoin with restricted privileges."""

    identity_verified: bool
    credentials_rotated: bool
    software_attested: bool
    behavior_verified: bool

    def all_passed(self) -> bool:
        return (
            self.identity_verified
            and self.credentials_rotated
            and self.software_attested
            and self.behavior_verified
        )


class VerifyBeforeIsolateHealer:
    """Exact implementation of Algorithm 1 with R8 verification and R9 ground-station reporting."""

    def __init__(
        self,
        digital_twin: DigitalTwin,
        risk_threshold: float = 0.65,
        persistence_windows: int = 3,
        min_delivery_ratio: float = 0.85,
    ) -> None:
        self.twin = digital_twin
        self.risk_threshold = risk_threshold
        self.persistence_windows = persistence_windows
        self.min_delivery_ratio = min_delivery_ratio
        self._high_risk_streak: Dict[str, int] = {}
        self.incident_reports: List[IncidentReport] = []

    def step(
        self,
        timestamp: float,
        suspect_node: str,
        source: str,
        destination: str,
        risk_score: float,
        mac_verified: bool = True,
        delivery_probe: Optional[Callable[[RouteAssessment], bool]] = None,
    ) -> HealingOutcome:
        """Execute Algorithm 1 for a single monitoring window."""
        if not mac_verified:
            report = IncidentReport(
                timestamp=timestamp,
                node_id=suspect_node,
                risk_score=1.0,
                status=HealingStatus.HARD_REJECTED,
                summary="Cryptographic verification failure triggered deterministic rejection.",
            )
            self.incident_reports.append(report)
            return HealingOutcome(
                suspect_node=suspect_node,
                selected_route=None,
                quarantine_decision="Hard Reject",
                status=HealingStatus.HARD_REJECTED,
                incident_report=report,
                reason="MAC/authentication failure bypasses R",
            )

        if risk_score >= self.risk_threshold:
            self._high_risk_streak[suspect_node] = self._high_risk_streak.get(suspect_node, 0) + 1
        else:
            self._high_risk_streak[suspect_node] = 0

        streak = self._high_risk_streak[suspect_node]
        # Algorithm 1 lines 3-4: R < theta for h consecutive windows
        if streak < self.persistence_windows:
            return HealingOutcome(
                suspect_node=suspect_node,
                selected_route=None,
                quarantine_decision="No Quarantine",
                status=HealingStatus.NORMAL,
                reason=f"persistence {streak}/{self.persistence_windows} below threshold",
            )

        # Algorithm 1 line 6: find feasible secure route excluding suspected UAV
        route = self.twin.find_best_trusted_route(
            source=source,
            destination=destination,
            excluded_nodes={suspect_node},
        )
        if not route.feasible:
            # Lines 13-14: preserve connectivity, request confirmation, report incident (R9)
            report = IncidentReport(
                timestamp=timestamp,
                node_id=suspect_node,
                risk_score=risk_score,
                status=HealingStatus.RECOVERY_PENDING,
                summary=f"No feasible trusted route excluding {suspect_node} ({route.reason}).",
            )
            self.incident_reports.append(report)
            return HealingOutcome(
                suspect_node=suspect_node,
                selected_route=None,
                quarantine_decision="Request Confirmation",
                status=HealingStatus.RECOVERY_PENDING,
                incident_report=report,
                reason=route.reason,
            )

        # Line 8: verify end-to-end delivery over P* before isolating suspect (R8)
        if delivery_probe is not None:
            delivered = bool(delivery_probe(route))
        else:
            delivered = route.expected_delivery_ratio >= self.min_delivery_ratio

        if delivered:
            node = self.twin.graph.nodes.get(suspect_node)
            if node is not None:
                node.quarantined = True
                node.credentials_valid = False
            report = IncidentReport(
                timestamp=timestamp,
                node_id=suspect_node,
                risk_score=risk_score,
                status=HealingStatus.NETWORK_HEALED,
                summary=(
                    f"Quarantined {suspect_node} after verified end-to-end delivery "
                    f"on route {' -> '.join(route.path)}."
                ),
                route_path=list(route.path),
            )
            self.incident_reports.append(report)
            return HealingOutcome(
                suspect_node=suspect_node,
                selected_route=route,
                quarantine_decision="Quarantine suspected UAV",
                status=HealingStatus.NETWORK_HEALED,
                incident_report=report,
                reason="verified alternative route; suspect isolated",
            )

        report = IncidentReport(
            timestamp=timestamp,
            node_id=suspect_node,
            risk_score=risk_score,
            status=HealingStatus.RECOVERY_FAILED,
            summary=f"Delivery verification failed on candidate route {' -> '.join(route.path)}.",
            route_path=list(route.path),
        )
        self.incident_reports.append(report)
        return HealingOutcome(
            suspect_node=suspect_node,
            selected_route=route,
            quarantine_decision="No Quarantine",
            status=HealingStatus.RECOVERY_FAILED,
            incident_report=report,
            reason="post-route delivery verification failed",
        )

    def authorize_device_rejoin(
        self,
        node_id: str,
        approver_role: NodeRole,
        checks: DeviceRecoveryCheck,
        delegated: bool = False,
    ) -> Tuple[bool, str]:
        """Separated device recovery: rejoin only with restricted privileges after full checks."""
        node = self.twin.graph.nodes.get(node_id)
        if node is None:
            return False, f"unknown node {node_id}"
        if not node.quarantined:
            return False, f"node {node_id} is not quarantined"

        allowed, rbac_msg = check_authorization(
            approver_role,
            Operation.AUTHORIZE_QUARANTINED_REJOIN,
            AuthContext(is_delegated=delegated, recovery_policy_satisfied=checks.all_passed()),
        )
        if not allowed:
            return False, rbac_msg
        if not checks.all_passed():
            return False, "device recovery checklist incomplete"

        node.quarantined = False
        node.credentials_valid = True
        node.restricted_rejoin = True
        node.trust = min(node.trust, 0.6)  # Restores restricted trust, NOT full trust!
        self._high_risk_streak[node_id] = 0
        return True, f"node {node_id} rejoined with restricted privileges"
