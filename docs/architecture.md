# CISHA-SAGIN Architecture

## 1. Hierarchical-Distributed SAGIN Topology

```mermaid
flowchart TD
    GS["L0: Ground Station\n(Incident Reports, Logging, Key Anchor)"]
    CMD["L0: Primary Commander\n(Digital Twin, Global Routing, Epoch k)"]
    SBY["L1: Standby Commander\n(Verified State Replica, Failover Ready)"]
    C1["L1: Cluster Coordinator A"]
    C2["L1: Cluster Coordinator B"]
    U1["L2: UAV 1"]
    U2["L2: UAV 2"]
    U3["L2: UAV 3"]
    U4["L2: UAV 4"]
    SAT["Space / Backhaul Endpoint"]

    SAT <--> GS
    GS <--> CMD
    CMD <--> SBY
    CMD <--> C1
    CMD <--> C2
    C1 <--> U1
    C1 <--> U2
    C2 <--> U3
    C2 <--> U4
    U2 -. Backup Relay .-> U3
```

## 2. Five-Stage Cyber-Immune Pipeline

```mermaid
flowchart LR
    T["Telemetry + Control Msg"] --> SEC["Stage 0: Message Security\nHMAC-SHA256 / AES-GCM\nFreshness, Replay, Epoch, RBAC"]
    SEC -- "Pass" --> PRE["Stage 1: Preprocessing\nR1 Schema Check\nEq. 8-9 Scaling\nScenario Split"]
    SEC -- "Fail" --> HR["Hard Security Reject\n(Bypasses Risk R!)"]
    PRE --> DET["Stage 2: Hybrid Detection\nK-Means (Eq. 10)\nXGBoost (Eq. 11-14)\nIsolation Forest (Eq. 15-16)"]
    DET --> RISK["Stage 3: Risk Fusion\n3-term (Eq. 17) / 4-term (Eq. 18)\nDigital Twin Check"]
    RISK --> REC["Stage 4: Constrained PPO\n+ Independent Safety Shield (R7)"]
    REC --> VER["Stage 5: Verify-Before-Isolate\n(Algorithm 1, R8)\n+ Ground Report (R9)"]
    DET -- "Unfamiliar" --> BUF["Protected Incident Buffer\n& Signed Model Registry"]
```

## 3. Verify-Before-Isolate Self-Healing (Algorithm 1)

1. Collect authenticated telemetry `X` and security events `S`.
2. Failed MAC/auth triggers deterministic `HARD_REJECT` bypassing `R`.
3. Compute `R` via Eq. 17/18; keep `No Quarantine` until `R >= tau_H` persists for `h` consecutive windows.
4. Search the Digital Twin for a feasible trusted route `P*` excluding the suspected UAV.
5. If no feasible route exists: preserve safety-critical connectivity, emit `Request Confirmation` and ground-station report (`R9`).
6. If `P*` exists: verify end-to-end delivery (`R8`). Only after verification passes is the suspect quarantined.
7. Device recovery (credential rotation, software attestation, behavior verification) is strictly separated from network recovery and restores **restricted privileges only**.

## 4. Commander Failover Sequence (Eq. 4–7)

```mermaid
sequenceDiagram
    participant C as Cluster Coordinator
    participant F as Failover Manager
    participant S as Standby Candidates
    participant GS as Ground Station

    C->>F: Request failover (primary lost/compromised)
    F->>F: Validate VerifiedState HMAC, epoch, version
    F->>S: Check identity, auth, quarantine, state age, reachability, quorum, tau <= tau_max
    alt Eligible candidates exist
        F->>F: Score S_i = wT*T + wD*D + wC*C + wL*L + wE*E
        F->>F: Break ties ONLY by hierarchy priority
        F->>S: Elect i*, advance leadership epoch
    else No eligible candidate or invalid state
        F->>GS: Enter safe FALLBACK mode (restrict global actions)
    end
```
