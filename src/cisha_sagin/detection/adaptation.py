"""Protected incident buffer & secure model adaptation/rollback (Section IV-F, R10)."""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from sklearn.cluster import KMeans

from cisha_sagin.models import NodeRole
from cisha_sagin.security.rbac import Operation, check_authorization


@dataclass
class IncidentBufferEntry:
    """Unfamiliar observation stored for human/offline investigation (NOT auto-labeled)."""

    timestamp: float
    source_id: str
    features: List[float]
    anomaly_score: float
    xgb_probability: float
    provenance_verified: bool
    source_trusted: bool
    status: str = "unconfirmed_anomaly"
    benign_explanation: Optional[str] = None


class ProtectedIncidentBuffer:
    """Separates anomaly discovery from training admission to resist data poisoning."""

    def __init__(self, max_entries: int = 500) -> None:
        self.max_entries = max_entries
        self.entries: List[IncidentBufferEntry] = []
        self.rejected_untrusted_count: int = 0

    def record(
        self,
        entry: IncidentBufferEntry,
        compromised_sources: Optional[Set[str]] = None,
    ) -> bool:
        """Store evidence only if provenance checks pass; untrusted sources are blocked."""
        blocked = compromised_sources or set()
        if not entry.provenance_verified or not entry.source_trusted or entry.source_id in blocked:
            self.rejected_untrusted_count += 1
            return False
        if len(self.entries) >= self.max_entries:
            self.entries.pop(0)
        self.entries.append(entry)
        return True

    def form_candidate_clusters(self, n_clusters: int = 2, seed: int = 42) -> Dict[int, int]:
        """Group repeated unconfirmed observations for analyst review (never auto-label attacks)."""
        if len(self.entries) < max(2, n_clusters):
            return {}
        X = np.asarray([e.features for e in self.entries], dtype=float)
        km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
        labels = km.fit_predict(X)
        counts: Dict[int, int] = {}
        for lbl in labels:
            counts[int(lbl)] = counts.get(int(lbl), 0) + 1
        return counts


@dataclass
class ModelArtifact:
    """Signed, versioned model metadata with validation results for safe deployment/rollback."""

    version: str
    sha256_digest: str
    signature_hmac: str
    metrics: Dict[str, float]
    trained_on_groups: List[str] = field(default_factory=list)
    approved_by: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class ModelRegistry:
    """Enforces signed artifact verification, update authority RBAC, and rollback."""

    def __init__(self, signing_key: bytes, min_validation_f1: float = 0.70) -> None:
        if len(signing_key) < 16:
            raise ValueError("Model signing key must be at least 16 bytes.")
        self._signing_key = signing_key
        self.min_validation_f1 = min_validation_f1
        self._history: List[ModelArtifact] = []
        self.active: Optional[ModelArtifact] = None

    def compute_digest(self, payload_bytes: bytes) -> str:
        return hashlib.sha256(payload_bytes).hexdigest()

    def sign_artifact(
        self,
        version: str,
        payload_bytes: bytes,
        metrics: Dict[str, float],
        trained_on_groups: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ModelArtifact:
        digest = self.compute_digest(payload_bytes)
        canonical = json.dumps(
            {"version": version, "sha256_digest": digest, "metrics": metrics},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        sig = hmac.new(self._signing_key, canonical, hashlib.sha256).hexdigest()
        return ModelArtifact(
            version=version,
            sha256_digest=digest,
            signature_hmac=sig,
            metrics=dict(metrics),
            trained_on_groups=list(trained_on_groups or []),
            metadata=dict(metadata or {}),
        )

    def deploy(
        self,
        artifact: ModelArtifact,
        payload_bytes: bytes,
        approver_id: str,
        approver_role: NodeRole,
    ) -> Tuple[bool, str]:
        # RBAC check (Table IV: only MODEL_UPDATE_AUTHORITY unless separately authorized)
        allowed, reason = check_authorization(approver_role, Operation.APPROVE_PRODUCTION_MODEL_UPDATE)
        if not allowed:
            return False, f"deployment denied: {reason}"

        # Integrity verification
        actual_digest = self.compute_digest(payload_bytes)
        if not hmac.compare_digest(actual_digest, artifact.sha256_digest):
            return False, "deployment denied: SHA-256 digest mismatch"

        canonical = json.dumps(
            {
                "version": artifact.version,
                "sha256_digest": artifact.sha256_digest,
                "metrics": artifact.metrics,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        expected_sig = hmac.new(self._signing_key, canonical, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected_sig, artifact.signature_hmac):
            return False, "deployment denied: invalid artifact signature"

        # Validation gate
        val_f1 = artifact.metrics.get("val_f1", 0.0)
        if val_f1 < self.min_validation_f1:
            return False, f"deployment denied: val_f1 {val_f1:.3f} < minimum {self.min_validation_f1:.3f}"

        if self.active is not None:
            self._history.append(self.active)
        artifact.approved_by = approver_id
        self.active = artifact
        return True, f"deployed model version {artifact.version}"

    def rollback(self) -> Tuple[bool, str]:
        if not self._history:
            return False, "rollback unavailable: no previous verified model"
        prev = self._history.pop()
        self.active = prev
        return True, f"rolled back to model version {prev.version}"
