# A Risk-Aware Cyber-Immune Framework for Self-Healing Multi-UAV Space–Air–Ground Integrated Networks Using Open-Set Threat Detection and Constrained Reinforcement Learning

**RL-Enhanced Complete Technical Manuscript & Experimental Output Package**

> **Author:** B N Harikrishna — Dept. of Computer Science & Engineering (AI & ML), VIT-AP University (`bnharikrishna90@gmail.com`)
> **Repository:** https://github.com/bnharikrishna90-2006/SAGIN
> **Scientific Honesty Notice:** All numerical RL training curves, Table VII ablation rows, and figures in this package come from the reproducible pure-NumPy **synthetic multi-agent CMDP simulator** (`scripts/run_rl_study.py`). Measured **NS-3** and **4-node Raspberry Pi** experimental entries in **Table VI** remain strictly marked `TBD` until executed on target simulation/hardware environments.

---

## Abstract (Updated with RL Results Summary)

Multi-UAV Space–Air–Ground Integrated Networks (SAGINs) face evolving cyber threats, dynamic wireless links, and tight onboard compute budgets. Building on the CISHA-SAGIN architecture—which integrates authenticated messaging (`HMAC-SHA256` / `AES-GCM`), Role-Based Access Control (Table IV), K-means link-state clustering, calibrated XGBoost classification, Isolation Forest open-set anomaly detection, four-term risk fusion, Digital Twin route evaluation, commander failover, and Algorithm 1 verify-before-isolate recovery—this enhanced edition formalizes and evaluates the **Risk-Aware Multi-Agent Reinforcement Learning (RAMRL-CMDP)** decision layer.

We define a complete 4-UAV cooperative Constrained Markov Decision Process (CMDP) with an 8-dimensional local-plus-coordinator observation space, 6 discrete recovery actions, multi-objective QoS/security reward function, explicit verify-before-isolate safety cost, Centralized-Training Decentralized-Execution (CTDE) parameter-sharing **PPO-Lagrangian** actor-critic with dual reward/cost critics, and an independent hard **Safety Shield**. Across **5 random seeds** (`42–46`) in the synthetic CMDP:
- Unconstrained PPO (`E5a`) achieves `90.7 ± 0.4%` PDR but incurs **`301.0` executed safety violations** per 40 eval episodes.
- Adding the Lagrangian dual penalty (`E5b`) reduces unsafe proposals by **85.8%** (`301.0 → 42.6`), yet soft constraints alone still fail to reach zero violations.
- Coupling PPO-Lagrangian with the independent hard **Safety Shield** (`E5c`, `E6`) enforces **`0.0` executed safety violations** and cuts mean recovery initiation time (`T_rec`) to **`0.47 ± 0.58` steps** (vs. `1.50 ± 0.04` in `E4`), while `E4` deterministic rules retain higher PDR (`94.5 ± 0.3%` vs. `84.0 ± 6.8%`) after 220 scratch-trained episodes—directly validating the paper's hybrid design keeping deterministic fallback and hard safety enforcement active alongside learned policies.

---

## Section V-G — Formal RAMRL-CMDP Formulation (Added)

### 1. Constrained Markov Decision Process (CMDP)

$$\mathcal{M}_c = (\mathcal{N}, \mathcal{S}, \mathcal{O}, \mathcal{A}, P, R, C, \gamma, d)$$

- **Agents ($\mathcal{N}$):** `N = 4` cooperative UAV nodes under **CTDE** parameter sharing (decentralized execution from local telemetry + coordinator-verified flags).
- **Discount factor & cost budget:** `γ = 0.99`, `d = 0.08` mean safety cost per episode.
- **Observation vector $o_i(t) \in [0, 1]^8$:**
  `[p_i, s_i, R_i, h_tilde_i, r_alt_i, v_e2e_i, b_i, q_i]`
  - `p_i`: calibrated XGBoost known-attack probability
  - `s_i`: Isolation Forest normalized anomaly score
  - `R_i`: four-term risk score (Eq. 18)
  - `h_tilde_i = min(1, streak_i / h_req)`: normalized risk persistence (`h_req = 3`)
  - `r_alt_i ∈ {0, 1}`: trusted alternate route exists in Digital Twin
  - `v_e2e_i ∈ {0, 1}`: end-to-end delivery verified on `P*`
  - `b_i ∈ [0, 1]`: normalized remaining battery
  - `q_i ∈ [0, 1]`: benign link-degradation / congestion context cue
- **Action space $\mathcal{A}$:** `{0: NO_OP, 1: ENHANCED_MONITOR, 2: RATE_LIMIT, 3: REROUTE, 4: REQUEST_CONFIRMATION, 5: QUARANTINE_NODE}`.

### 2. Multi-Objective Reward & Explicit Safety Cost

$$r_{i,t} = 1.5\,\text{PDR}_{i,t} - 0.6\,\text{clip}\!\left(\frac{D_{i,t}}{180}, 0, 1.5\right) - 0.2\,e_{i,t} + 3.0\,g_{i,t}^{\text{heal}} - 3.5\,g_{i,t}^{\text{fp}} - 0.15\,g_{i,t}^{\text{ch}}$$

$$c_{i,t} = \mathbf{1}[\text{quarantine w/o persistence, alt route \& e2e verify}] + \mathbf{1}[\text{benign node quarantined}] + 0.5\,\mathbf{1}[\text{unsafe reroute}]$$

### 3. CTDE PPO-Lagrangian Objective & Algorithm 2

- **1-step TD residual & GAE (`λ_GAE = 0.95`):** $\delta_t = r_t + \gamma(1-d_t)V(o_{t+1}) - V(o_t)$.
- **Balanced Lagrangian Advantage:** $\hat{A}_t^{\text{lag}} = \tilde{A}_t^R - \lambda_k \hat{A}_t^C$ (normalized reward advantage minus raw cost advantage, preventing risk-averse `NO_OP` collapse).
- **Clipped Surrogate Objective (`ε = 0.2`):** $L^{\text{CLIP}}(\theta) = \mathbb{E}_t[\min(r_t\hat{A}_t^{\text{lag}}, \text{clip}(r_t, 1-\varepsilon, 1+\varepsilon)\hat{A}_t^{\text{lag}})]$, with batch-averaged gradients clipped at norm `2.0`.
- **Dual Multiplier Update:** $\lambda_{k+1} = \text{clip}(\lambda_k + \eta_\lambda(\bar{J}_C - d),\, 0,\, \lambda_{\max})$, using `raw_cost` proposals so the policy learns safety internally even while the **independent hard Safety Shield** blocks execution.

```text
Algorithm 2: Constrained Multi-Agent PPO-Lagrangian + Safety Shield (RAMRL-CMDP)
Input: Shared actor θ, reward critic φ_R, cost critic φ_C, dual λ_0=0.15, budget d=0.08,
       step η_λ=0.08, λ_max=1.5, clip ε=0.2, safety shield S_safe
1: for episode = 1 .. E do
2:   Reset N=4 UAV nodes across {benign, congestion, known_attack, unseen_attack}
3:   for t = 1 .. T do
4:     For each active UAV i, observe o_i(t) and sample raw action a_i^raw ~ π_θ(·|o_i)
5:     Compute raw proposal cost c_i^raw = C(s_t, a_i^raw)
6:     Filter via independent shield: a_i^exec = S_safe(o_i(t), a_i^raw, RBAC, epoch, MAC)
7:     Execute a^exec; record (o_i, a_i^raw, log π_θ(a_i^raw), r_i, c_i^raw, V_R, V_C)
8:   Every B=4 episodes:
9:     Compute GAE reward/cost advantages and combined A^lag = norm(A^R) - λ * A^C
10:    Run K=4 epochs of clipped PPO actor ascent + reward/cost critic MSE descent
11:    Average gradients over batch FIRST, then clip each parameter tensor norm ≤ 2.0
12:    Update dual multiplier λ ← clip(λ + η_λ * (mean_cost - d), 0, λ_max)
```

---

## Section VI-E.9 — Worked RL Calculations (9/9 Verified Automatically)

| # | Calculation | Computed | Expected | Status |
|---|---|---:|---:|---|
| 9a | Reward (verified heal: `PDR=0.96, D=33ms, e=0.18, g_heal=1.2`) | `4.8940` | `4.8940` | PASS |
| 9b | Reward (congestion rate-limit: `PDR=0.90, D=72ms, e=0.10, g_heal=0.35`) | `2.1400` | `2.1400` | PASS |
| 9c | Safety cost (premature quarantine, unverified route) | `1.0000` | `1.0000` | PASS |
| 9d | Safety cost (verified quarantine after persistence + alt route + e2e) | `0.0000` | `0.0000` | PASS |
| 9e | Safety cost (benign node quarantined) | `1.0000` | `1.0000` | PASS |
| 9f | GAE 1-step TD error (`r=2.494, V_t=1.20, V_{t+1}=1.50, γ=0.99`) | `2.7790` | `2.7790` | PASS |
| 9g | PPO clipped surrogate (`r_t=1.3, A_t=+2.0, ε=0.2`) | `2.4000` | `2.4000` | PASS |
| 9h | PPO clipped surrogate (`r_t=1.3, A_t=-1.0, ε=0.2`) | `-1.3000` | `-1.3000` | PASS |
| 9i | Dual multiplier update (`λ_0=0.50, J_C=0.14, d=0.02, η=0.50`) | `0.5600` | `0.5600` | PASS |

*(All 45 original worked calculations 1–10 also pass via `scripts/verify_worked_calculations.py`, including the transparent rounding note on Calculation 5e: exact `9.3835` vs printed `9.31`.)*

---

## Table VII — Multi-Seed RAMRL-CMDP Ablation Results (Synthetic)

*5 random seeds (`42–46`), `220` training / `40` evaluation episodes per seed, `4` cooperative UAV agents. **NOT** measured NS-3 or Raspberry Pi results.*

| ID | Method | PDR (%) | Latency (ms) | `T_rec` (steps) | `U_q` (%) | Raw Viol. | Exec. Viol. | Shield Blocks |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **E1** | Conventional Routing (no defense) | `76.8 ± 1.0` | `92.5 ± 2.6` | `–` | `0.0 ± 0.0` | `0.0` | **`0.0`** | `0.0` |
| **E4** | Deterministic Rules + Safety Shield | `94.5 ± 0.3` | `42.9 ± 1.7` | `1.50 ± 0.04` | `0.0 ± 0.0` | `0.0` | **`0.0`** | `0.0` |
| **E5a** | Unconstrained PPO (no Lag, no shield) | `90.7 ± 0.4` | `50.7 ± 2.0` | `1.67 ± 1.02` | `0.0 ± 0.0` | `301.0` | **`301.0`** | `0.0` |
| **E5b** | PPO-Lagrangian (soft cost, no shield) | `87.6 ± 4.8` | `61.8 ± 16.1` | `2.04 ± 1.80` | `0.0 ± 0.0` | `42.6` | **`42.6`** | `0.0` |
| **E5c** | Constrained PPO + Safety Shield | `83.0 ± 7.6` | `74.6 ± 23.1` | `0.47 ± 0.58` | `0.0 ± 0.0` | `39.2` | **`0.0`** | `39.2` |
| **E6** | Full RAMRL CISHA-SAGIN (CTDE + Lag + Shield) | `84.0 ± 6.8` | `73.5 ± 22.4` | `0.47 ± 0.58` | `0.0 ± 0.0` | `37.2` | **`0.0`** | `37.2` |

### Table VI Status (Original Measured NS-3 / Raspberry Pi Slots Preserved Honestly)

| Config | Precision | Recall | F1 | FPR (%) | PDR (%) | Latency (ms) | `T_rec` (s) | `U_q` (%) | CPU / Energy |
|---|---|---|---|---|---|---|---|---|---|
| E1 Conventional routing | – | – | – | – | TBD | TBD | – | – | TBD |
| E2 K-means + XGBoost | `0.9890†` | `0.9656†` | `0.9771†` | `0.37†` | TBD | TBD | – | – | TBD |
| E3 + Isolation Forest + calibration | TBD | TBD | TBD | TBD | TBD | TBD | – | – | TBD |
| E4 Hybrid + deterministic rules | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| E5 Hybrid + PPO + shield | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| E6 Complete CISHA-SAGIN | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

---

## Generated RL Figures

### Fig. 10 — Multi-Seed Learning Curves (Reward, Violations & Lagrangian λ)
![RL Learning Curves](../outputs/figures/rl_learning_curves.png)

### Fig. 11 — E1 vs E4 vs E5a–c vs E6 Ablation Comparison (Mean ± Std, 5 Seeds)
![RL Ablation](../outputs/figures/rl_ablation_comparison.png)

### Fig. 12 — Learned E6 Executed Action Distribution by Scenario
![Action Distribution](../outputs/figures/rl_action_distribution.png)

### Fig. 13 — Worked PPO Clipped Surrogate Verification (`ε = 0.2`)
![PPO Clipped](../outputs/figures/rl_worked_example.png)

---

## Discussion, Honest Findings & Future Work

1. **Soft constraints vs. hard safety shields:** PPO-Lagrangian (`E5b`) reduces unsafe proposals by **85.8%** relative to unconstrained PPO (`E5a`: `301.0 → 42.6`), confirming that dual optimization teaches risk-aware action preferences—but soft penalties alone still leave unacceptable residual violations in safety-critical UAV swarms. Adding the deterministic Safety Shield (`E5c`, `E6`) eliminates executed violations completely (**`0.0`**).
2. **Deterministic baseline competitiveness:** After `220` pure-NumPy scratch-training episodes, `E4` deterministic rules (`94.5%` PDR, `42.9 ms`) outperform `E6` (`84.0%` PDR, `73.5 ms`), demonstrating real variance in scratch-trained RL and directly justifying CISHA-SAGIN's core architectural choice: **keep the deterministic fallback and hard Safety Shield active**.
3. **Next steps before claiming real-world RL gains:** (i) warm-start PPO via behavior cloning from `E4` before fine-tuning under adversarial shifts, (ii) migrate large-scale training to PyTorch/Stable-Baselines3 across larger NS-3 topologies with real packet drops and satellite backhaul delay, (iii) evaluate edge inference CPU/RAM/energy on the 4-node Raspberry Pi prototype to fill Table VI's `TBD` cells.
