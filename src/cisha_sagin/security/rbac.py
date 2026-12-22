"""Role-Based Authorization Matrix implementing Table IV exactly."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Tuple

from cisha_sagin.models import NodeRole


class Operation(str, Enum):
    """Operations listed in Table IV of the CISHA-SAGIN specification."""

    SUBMIT_TELEMETRY = "submit_authenticated_telemetry"
    REPORT_SUSPECTED_ATTACK = "report_suspected_attack"
    COORDINATE_LOCAL_RECOVERY = "coordinate_local_recovery"
    REQUEST_COMMANDER_FAILOVER = "request_commander_failover"
    APPROVE_GLOBAL_LEADERSHIP_TRANSITION = "approve_global_leadership_transition"
    EXECUTE_GLOBAL_ROUTING_CHANGES = "execute_global_routing_changes"
    ENFORCE_QUARANTINE = "enforce_quarantine"
    APPROVE_PRODUCTION_MODEL_UPDATE = "approve_production_model_update"
    AUTHORIZE_QUARANTINED_REJOIN = "authorize_quarantined_rejoin"


class PermissionLevel(str, Enum):
    """Cell values from Table IV."""

    YES = "yes"
    AS_REQUIRED = "as_required"
    NO = "no"
    RESTRICTED = "restricted"
    POLICY_BASED = "policy_based"
    IF_TRUSTED = "if_trusted"
    IF_AUTHORIZED = "if_authorized"
    DELEGATED_ONLY = "delegated_only"
    DELEGATED_SCOPE = "delegated_scope"
    AUTHORIZED_SCOPE = "authorized_scope"
    LOCAL_POLICY_ONLY = "local_policy_only"
    SUBJECT_TO_SAFETY = "subject_to_safety_checks"
    SEPARATELY_AUTHORIZED = "unless_separately_authorized"
    RECOVERY_POLICY = "according_to_recovery_policy"


# Direct encoding of Table IV (rows = operations, columns = roles).
# Ground station holds explicit supervisory/report rights and no silent override of
# model-update approval unless separately authorized.
RBAC_MATRIX: Dict[Operation, Dict[NodeRole, PermissionLevel]] = {
    Operation.SUBMIT_TELEMETRY: {
        NodeRole.REGULAR_UAV: PermissionLevel.YES,
        NodeRole.CLUSTER_COORDINATOR: PermissionLevel.YES,
        NodeRole.COMMANDER: PermissionLevel.YES,
        NodeRole.MODEL_UPDATE_AUTHORITY: PermissionLevel.AS_REQUIRED,
        NodeRole.GROUND_STATION: PermissionLevel.YES,
    },
    Operation.REPORT_SUSPECTED_ATTACK: {
        NodeRole.REGULAR_UAV: PermissionLevel.YES,
        NodeRole.CLUSTER_COORDINATOR: PermissionLevel.YES,
        NodeRole.COMMANDER: PermissionLevel.YES,
        NodeRole.MODEL_UPDATE_AUTHORITY: PermissionLevel.NO,
        NodeRole.GROUND_STATION: PermissionLevel.YES,
    },
    Operation.COORDINATE_LOCAL_RECOVERY: {
        NodeRole.REGULAR_UAV: PermissionLevel.RESTRICTED,
        NodeRole.CLUSTER_COORDINATOR: PermissionLevel.YES,
        NodeRole.COMMANDER: PermissionLevel.YES,
        NodeRole.MODEL_UPDATE_AUTHORITY: PermissionLevel.NO,
        NodeRole.GROUND_STATION: PermissionLevel.YES,
    },
    Operation.REQUEST_COMMANDER_FAILOVER: {
        NodeRole.REGULAR_UAV: PermissionLevel.POLICY_BASED,
        NodeRole.CLUSTER_COORDINATOR: PermissionLevel.YES,
        NodeRole.COMMANDER: PermissionLevel.IF_TRUSTED,
        NodeRole.MODEL_UPDATE_AUTHORITY: PermissionLevel.NO,
        NodeRole.GROUND_STATION: PermissionLevel.YES,
    },
    Operation.APPROVE_GLOBAL_LEADERSHIP_TRANSITION: {
        NodeRole.REGULAR_UAV: PermissionLevel.NO,
        NodeRole.CLUSTER_COORDINATOR: PermissionLevel.DELEGATED_ONLY,
        NodeRole.COMMANDER: PermissionLevel.IF_AUTHORIZED,
        NodeRole.MODEL_UPDATE_AUTHORITY: PermissionLevel.NO,
        NodeRole.GROUND_STATION: PermissionLevel.YES,
    },
    Operation.EXECUTE_GLOBAL_ROUTING_CHANGES: {
        NodeRole.REGULAR_UAV: PermissionLevel.NO,
        NodeRole.CLUSTER_COORDINATOR: PermissionLevel.DELEGATED_ONLY,
        NodeRole.COMMANDER: PermissionLevel.SUBJECT_TO_SAFETY,
        NodeRole.MODEL_UPDATE_AUTHORITY: PermissionLevel.NO,
        NodeRole.GROUND_STATION: PermissionLevel.SUBJECT_TO_SAFETY,
    },
    Operation.ENFORCE_QUARANTINE: {
        NodeRole.REGULAR_UAV: PermissionLevel.LOCAL_POLICY_ONLY,
        NodeRole.CLUSTER_COORDINATOR: PermissionLevel.DELEGATED_SCOPE,
        NodeRole.COMMANDER: PermissionLevel.AUTHORIZED_SCOPE,
        NodeRole.MODEL_UPDATE_AUTHORITY: PermissionLevel.NO,
        NodeRole.GROUND_STATION: PermissionLevel.AUTHORIZED_SCOPE,
    },
    Operation.APPROVE_PRODUCTION_MODEL_UPDATE: {
        NodeRole.REGULAR_UAV: PermissionLevel.NO,
        NodeRole.CLUSTER_COORDINATOR: PermissionLevel.NO,
        NodeRole.COMMANDER: PermissionLevel.SEPARATELY_AUTHORIZED,
        NodeRole.MODEL_UPDATE_AUTHORITY: PermissionLevel.YES,
        NodeRole.GROUND_STATION: PermissionLevel.NO,
    },
    Operation.AUTHORIZE_QUARANTINED_REJOIN: {
        NodeRole.REGULAR_UAV: PermissionLevel.NO,
        NodeRole.CLUSTER_COORDINATOR: PermissionLevel.DELEGATED_ONLY,
        NodeRole.COMMANDER: PermissionLevel.RECOVERY_POLICY,
        NodeRole.MODEL_UPDATE_AUTHORITY: PermissionLevel.NO,
        NodeRole.GROUND_STATION: PermissionLevel.RECOVERY_POLICY,
    },
}


@dataclass
class AuthContext:
    """Runtime conditions checked for conditional permissions in Table IV."""

    is_trusted: bool = True
    is_delegated: bool = False
    is_authorized: bool = False
    policy_satisfied: bool = False
    within_scope: bool = False
    safety_checked: bool = False
    separately_authorized: bool = False
    recovery_policy_satisfied: bool = False
    required_context: bool = True


def get_permission_level(role: NodeRole, operation: Operation) -> PermissionLevel:
    return RBAC_MATRIX[operation][role]


def check_authorization(
    role: NodeRole,
    operation: Operation,
    context: AuthContext | None = None,
) -> Tuple[bool, str]:
    """Evaluate whether a role may execute an operation under the given context (R6)."""
    ctx = context or AuthContext()
    level = get_permission_level(role, operation)

    if level == PermissionLevel.YES:
        return True, f"allowed ({role.value}: yes)"
    if level == PermissionLevel.AS_REQUIRED:
        return (
            (True, f"allowed ({role.value}: as required)")
            if ctx.required_context
            else (False, f"denied ({role.value}: not required in current context)")
        )
    if level == PermissionLevel.NO:
        return False, f"denied ({role.value} cannot perform {operation.value})"
    if level in (PermissionLevel.RESTRICTED, PermissionLevel.LOCAL_POLICY_ONLY, PermissionLevel.POLICY_BASED):
        return (
            (True, f"allowed ({role.value}: {level.value} satisfied)")
            if ctx.policy_satisfied
            else (False, f"denied ({role.value}: {level.value} not satisfied)")
        )
    if level == PermissionLevel.IF_TRUSTED:
        return (
            (True, f"allowed ({role.value}: trusted)")
            if ctx.is_trusted
            else (False, f"denied ({role.value}: node not trusted)")
        )
    if level == PermissionLevel.IF_AUTHORIZED:
        return (
            (True, f"allowed ({role.value}: explicitly authorized)")
            if ctx.is_authorized
            else (False, f"denied ({role.value}: lacks authorization)")
        )
    if level == PermissionLevel.DELEGATED_ONLY:
        return (
            (True, f"allowed ({role.value}: delegated)")
            if ctx.is_delegated
            else (False, f"denied ({role.value}: requires explicit delegation)")
        )
    if level == PermissionLevel.DELEGATED_SCOPE:
        return (
            (True, f"allowed ({role.value}: delegated scope)")
            if (ctx.is_delegated and ctx.within_scope)
            else (False, f"denied ({role.value}: requires delegation and scope)")
        )
    if level == PermissionLevel.AUTHORIZED_SCOPE:
        return (
            (True, f"allowed ({role.value}: authorized scope)")
            if (ctx.is_authorized and ctx.within_scope)
            else (False, f"denied ({role.value}: requires authorization within scope)")
        )
    if level == PermissionLevel.SUBJECT_TO_SAFETY:
        return (
            (True, f"allowed ({role.value}: safety checks passed)")
            if ctx.safety_checked
            else (False, f"denied ({role.value}: independent safety checks not passed)")
        )
    if level == PermissionLevel.SEPARATELY_AUTHORIZED:
        return (
            (True, f"allowed ({role.value}: separately authorized)")
            if ctx.separately_authorized
            else (False, f"denied ({role.value}: requires separate model-update authority)")
        )
    if level == PermissionLevel.RECOVERY_POLICY:
        return (
            (True, f"allowed ({role.value}: recovery policy satisfied)")
            if ctx.recovery_policy_satisfied
            else (False, f"denied ({role.value}: recovery policy checks incomplete)")
        )
    return False, f"denied (unhandled permission level: {level})"
