"""Secure inter-node communication interface (Section IV-D, Requirements R4, R5, R6).

Supports:
- Canonical serialization binding header metadata and payload together
- HMAC-SHA256 using Python stdlib (zero external dependencies)
- Optional AES-GCM authenticated encryption when `cryptography` is installed
- Key provisioning, rotation, and credential revocation
- Freshness checks, replay protection (per-sender sequence + message ID tracking)
- Leadership-epoch enforcement for coordinator/commander control commands
- Role-based authorization checks via Table IV
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

from cisha_sagin.models import NodeRole, SecurityEvent
from cisha_sagin.security.rbac import AuthContext, Operation, check_authorization


EPOCH_PROTECTED_OPS: Set[Operation] = {
    Operation.EXECUTE_GLOBAL_ROUTING_CHANGES,
    Operation.APPROVE_GLOBAL_LEADERSHIP_TRANSITION,
    Operation.ENFORCE_QUARANTINE,
}


def _canonical_bytes(header: Dict[str, Any], payload: Dict[str, Any]) -> bytes:
    """Serialize header and payload deterministically so metadata is bound to content."""
    envelope = {"header": header, "payload": payload}
    return json.dumps(envelope, sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass
class KeyRecord:
    """Provisioned identity record for a node."""

    node_id: str
    role: NodeRole
    key: bytes
    key_version: int = 1
    revoked: bool = False


class KeyStore:
    """Trusted key-provisioning, rotation, and revocation registry."""

    def __init__(self) -> None:
        self._records: Dict[str, KeyRecord] = {}

    def provision(self, node_id: str, role: NodeRole, key: bytes | None = None) -> KeyRecord:
        secret_key = key if key is not None else secrets.token_bytes(32)
        if len(secret_key) < 16:
            raise ValueError("Shared key must be at least 16 bytes.")
        rec = KeyRecord(node_id=node_id, role=role, key=secret_key, key_version=1, revoked=False)
        self._records[node_id] = rec
        return rec

    def rotate(self, node_id: str, new_key: bytes | None = None) -> KeyRecord:
        rec = self._records[node_id]
        secret_key = new_key if new_key is not None else secrets.token_bytes(32)
        if len(secret_key) < 16:
            raise ValueError("Shared key must be at least 16 bytes.")
        updated = KeyRecord(
            node_id=node_id,
            role=rec.role,
            key=secret_key,
            key_version=rec.key_version + 1,
            revoked=False,
        )
        self._records[node_id] = updated
        return updated

    def revoke(self, node_id: str) -> None:
        if node_id in self._records:
            self._records[node_id].revoked = True

    def get(self, node_id: str) -> Optional[KeyRecord]:
        return self._records.get(node_id)


@dataclass
class SecureMessage:
    """Common message-security envelope matching Section IV-D header fields."""

    sender_id: str
    destination_id: str
    msg_type: str
    msg_id: str
    sequence_number: int
    timestamp: float
    leadership_epoch: int
    key_version: int
    auth_mode: str  # "hmac_sha256" or "aes_gcm"
    payload: Dict[str, Any]
    auth_tag: str
    nonce: Optional[str] = None
    ciphertext: Optional[str] = None

    def header_dict(self) -> Dict[str, Any]:
        return {
            "sender_id": self.sender_id,
            "destination_id": self.destination_id,
            "msg_type": self.msg_type,
            "msg_id": self.msg_id,
            "sequence_number": self.sequence_number,
            "timestamp": self.timestamp,
            "leadership_epoch": self.leadership_epoch,
            "key_version": self.key_version,
            "auth_mode": self.auth_mode,
        }


@dataclass
class VerificationResult:
    """Outcome of message verification; failures trigger deterministic hard rejection."""

    accepted: bool
    reason: str
    hard_reject: bool = False
    decrypted_payload: Optional[Dict[str, Any]] = None
    event: Optional[SecurityEvent] = None


class MessageSecurityLayer:
    """Signs and verifies inter-node messages with replay and RBAC enforcement."""

    def __init__(
        self,
        key_store: KeyStore,
        auth_mode: str = "hmac_sha256",
        max_clock_skew_sec: float = 5.0,
        replay_window_size: int = 256,
        current_epoch: int = 1,
    ) -> None:
        if auth_mode not in ("hmac_sha256", "aes_gcm"):
            raise ValueError(f"Unsupported auth_mode: {auth_mode}")
        if auth_mode == "aes_gcm":
            self._require_cryptography()
        self.key_store = key_store
        self.auth_mode = auth_mode
        self.max_clock_skew_sec = max_clock_skew_sec
        self.replay_window_size = replay_window_size
        self.current_epoch = current_epoch
        self._last_seq: Dict[str, int] = {}
        self._seen_msg_ids: Deque[str] = deque(maxlen=replay_window_size)
        self._seen_msg_id_set: Set[str] = set()
        self.events: List[SecurityEvent] = []
        self.stats: Dict[str, int] = {
            "verified": 0,
            "rejected_auth": 0,
            "rejected_replay": 0,
            "rejected_stale": 0,
            "rejected_epoch": 0,
            "rejected_rbac": 0,
        }

    @staticmethod
    def _require_cryptography() -> Any:
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # type: ignore

            return AESGCM
        except ImportError as exc:
            raise RuntimeError(
                "auth_mode='aes_gcm' requires the optional 'cryptography' package. "
                "Install it with: pip install 'cisha-sagin[crypto]'"
            ) from exc

    def advance_epoch(self, new_epoch: int) -> None:
        if new_epoch <= self.current_epoch:
            raise ValueError(
                f"Leadership epoch must advance strictly (current={self.current_epoch}, got={new_epoch})."
            )
        self.current_epoch = new_epoch

    def sign(
        self,
        sender_id: str,
        destination_id: str,
        msg_type: str,
        sequence_number: int,
        timestamp: float,
        payload: Dict[str, Any],
        leadership_epoch: Optional[int] = None,
        msg_id: Optional[str] = None,
    ) -> SecureMessage:
        rec = self.key_store.get(sender_id)
        if rec is None:
            raise KeyError(f"Unknown sender identity: {sender_id}")
        if rec.revoked:
            raise PermissionError(f"Sender credentials revoked: {sender_id}")

        epoch = self.current_epoch if leadership_epoch is None else leadership_epoch
        mid = msg_id or secrets.token_hex(8)
        msg = SecureMessage(
            sender_id=sender_id,
            destination_id=destination_id,
            msg_type=msg_type,
            msg_id=mid,
            sequence_number=sequence_number,
            timestamp=timestamp,
            leadership_epoch=epoch,
            key_version=rec.key_version,
            auth_mode=self.auth_mode,
            payload=payload if self.auth_mode == "hmac_sha256" else {},
            auth_tag="",
        )
        if self.auth_mode == "hmac_sha256":
            raw = _canonical_bytes(msg.header_dict(), msg.payload)
            msg.auth_tag = hmac.new(rec.key, raw, hashlib.sha256).hexdigest()
        else:
            aesgcm_cls = self._require_cryptography()
            key_32 = hashlib.sha256(rec.key).digest()
            nonce = secrets.token_bytes(12)
            aad = json.dumps(msg.header_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
            plaintext = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ct_and_tag = aesgcm_cls(key_32).encrypt(nonce, plaintext, aad)
            msg.nonce = base64.b64encode(nonce).decode("ascii")
            msg.ciphertext = base64.b64encode(ct_and_tag).decode("ascii")
            msg.auth_tag = hashlib.sha256(ct_and_tag[-16:]).hexdigest()
        return msg

    def _reject(
        self,
        msg: SecureMessage,
        now_ts: float,
        stat_key: str,
        reason: str,
        severity: str = "high",
    ) -> VerificationResult:
        self.stats[stat_key] = self.stats.get(stat_key, 0) + 1
        event = SecurityEvent(
            timestamp=now_ts,
            sender_id=msg.sender_id,
            destination_id=msg.destination_id,
            msg_id=msg.msg_id,
            reason=reason,
            severity=severity,
            hard_reject=True,
            details={"msg_type": msg.msg_type, "category": stat_key},
        )
        self.events.append(event)
        return VerificationResult(accepted=False, reason=reason, hard_reject=True, event=event)

    def _remember_msg_id(self, msg_id: str) -> None:
        if len(self._seen_msg_ids) == self._seen_msg_ids.maxlen:
            oldest = self._seen_msg_ids.popleft()
            self._seen_msg_id_set.discard(oldest)
        self._seen_msg_ids.append(msg_id)
        self._seen_msg_id_set.add(msg_id)

    def verify(
        self,
        msg: SecureMessage,
        now_ts: float,
        operation: Optional[Operation] = None,
        auth_context: Optional[AuthContext] = None,
    ) -> VerificationResult:
        rec = self.key_store.get(msg.sender_id)
        if rec is None:
            return self._reject(msg, now_ts, "rejected_auth", "unknown sender identity")
        if rec.revoked:
            return self._reject(msg, now_ts, "rejected_auth", "sender credentials revoked")
        if msg.key_version != rec.key_version:
            return self._reject(msg, now_ts, "rejected_auth", "stale or mismatched key version")

        # Cryptographic integrity + origin verification (never diluted into R)
        decrypted_payload: Dict[str, Any]
        if msg.auth_mode == "hmac_sha256":
            raw = _canonical_bytes(msg.header_dict(), msg.payload)
            expected = hmac.new(rec.key, raw, hashlib.sha256).hexdigest()
            if not hmac.compare_digest(expected, msg.auth_tag):
                return self._reject(msg, now_ts, "rejected_auth", "invalid HMAC-SHA256 tag")
            decrypted_payload = msg.payload
        elif msg.auth_mode == "aes_gcm":
            try:
                aesgcm_cls = self._require_cryptography()
                key_32 = hashlib.sha256(rec.key).digest()
                nonce = base64.b64decode(msg.nonce or "")
                ct_and_tag = base64.b64decode(msg.ciphertext or "")
                aad = json.dumps(msg.header_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
                plaintext = aesgcm_cls(key_32).decrypt(nonce, ct_and_tag, aad)
                decrypted_payload = json.loads(plaintext.decode("utf-8"))
            except Exception:
                return self._reject(msg, now_ts, "rejected_auth", "AES-GCM decryption/authentication failed")
        else:
            return self._reject(msg, now_ts, "rejected_auth", f"unsupported auth_mode: {msg.auth_mode}")

        # Freshness / clock-skew validation
        if abs(now_ts - msg.timestamp) > self.max_clock_skew_sec:
            return self._reject(
                msg,
                now_ts,
                "rejected_stale",
                f"message timestamp outside clock skew window ({abs(now_ts - msg.timestamp):.2f}s)",
                severity="medium",
            )

        # Replay validation: unique msg_id + monotonic per-sender sequence number
        if msg.msg_id in self._seen_msg_id_set:
            return self._reject(msg, now_ts, "rejected_replay", "replayed message identifier")
        last_seq = self._last_seq.get(msg.sender_id)
        if last_seq is not None and msg.sequence_number <= last_seq:
            return self._reject(
                msg,
                now_ts,
                "rejected_replay",
                f"reused or out-of-order sequence number ({msg.sequence_number} <= {last_seq})",
            )

        # Leadership epoch validation for global control operations
        if operation in EPOCH_PROTECTED_OPS and msg.leadership_epoch < self.current_epoch:
            return self._reject(
                msg,
                now_ts,
                "rejected_epoch",
                f"stale leadership epoch ({msg.leadership_epoch} < {self.current_epoch})",
            )

        # Role-based authorization check (Table IV)
        if operation is not None:
            allowed, auth_reason = check_authorization(rec.role, operation, auth_context)
            if not allowed:
                return self._reject(msg, now_ts, "rejected_rbac", auth_reason)

        # Commit replay state only after all checks succeed
        self._last_seq[msg.sender_id] = msg.sequence_number
        self._remember_msg_id(msg.msg_id)
        self.stats["verified"] += 1
        return VerificationResult(
            accepted=True,
            reason="verified",
            hard_reject=False,
            decrypted_payload=decrypted_payload,
        )
