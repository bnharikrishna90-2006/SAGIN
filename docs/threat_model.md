# Threat Model & RBAC Enforcement (Tables III & IV)

## Threat Coverage (Table III)

| Threat | Mitigation Control | Code Location |
|---|---|---|
| Node impersonation | KeyStore identity verification, HMAC-SHA256 / AES-GCM, hard rejection | `src/cisha_sagin/security/messaging.py` |
| Message replay / modification | Canonical metadata+payload auth, monotonic sequence tracking, msg_id window, clock-skew check | `src/cisha_sagin/security/messaging.py` |
| Compromised commander | Epoch advancement, mandatory eligibility checks, Eq. 4–7 failover, quorum guard, fallback mode | `src/cisha_sagin/coordination/failover.py` |
| Malicious relay behavior | XGBoost + Isolation Forest + risk fusion + Digital Twin trusted routing + Algorithm 1 quarantine | `src/cisha_sagin/risk/`, `src/cisha_sagin/recovery/healing.py` |
| Denial of service | Rate limiting action, traffic control, alternative trusted routing | `src/cisha_sagin/recovery/env.py`, `src/cisha_sagin/risk/digital_twin.py` |
| Telemetry manipulation | Source verification, bounds checking (R1), twin discrepancy tracking, staleness uncertainty | `src/cisha_sagin/data/preprocessing.py`, `src/cisha_sagin/risk/digital_twin.py` |
| Adversarial model manipulation | Protected incident buffer (blocks untrusted sources), SHA-256 + HMAC-signed artifacts, validation gate, rollback | `src/cisha_sagin/detection/adaptation.py` |
| Unauthorized recovery action | Table IV RBAC matrix, leadership epoch check, independent Safety Shield | `src/cisha_sagin/security/rbac.py`, `src/cisha_sagin/recovery/safety_shield.py` |

## Assumptions & Explicit Boundaries
- Cryptographic primitives (`hmac`, `hashlib`, optional `cryptography` AES-GCM) and key provisioning are assumed uncompromised.
- Authentication proves **origin and integrity**, not truthfulness of compromised authenticated telemetry; behavioral ML and consistency checks remain active.
- Hard security failures (invalid MAC, revoked key, replay, stale epoch) **never** get diluted into the weighted risk score `R`.
