# Multi-Seed RAMRL-CMDP Ablation Results (Synthetic)

> **Disclaimer:** SYNTHETIC multi-agent CMDP simulation — NOT measured NS-3 or Raspberry Pi hardware results. Seeds: `[42, 43, 44, 45, 46]` (`220` train / `40` eval episodes per seed, 4 cooperative UAV agents).

| ID | Method | PDR (%) | Latency (ms) | `T_rec` (steps) | `U_q` (%) | Raw Viol. | Exec. Viol. | Shield Blocks |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **E1** | Conventional Routing (no defense) | 76.8 ± 1.0 | 92.5 ± 2.6 | 0.00 ± 0.00 | 0.0 ± 0.0 | 0.0 | **0.0** | 0.0 |
| **E4** | Deterministic Rules + Safety Shield | 94.5 ± 0.3 | 42.9 ± 1.7 | 1.50 ± 0.04 | 0.0 ± 0.0 | 0.0 | **0.0** | 0.0 |
| **E5a** | Unconstrained PPO (no Lag, no shield) | 90.7 ± 0.4 | 50.7 ± 2.0 | 1.67 ± 1.02 | 0.0 ± 0.0 | 301.0 | **301.0** | 0.0 |
| **E5b** | PPO-Lagrangian (soft cost, no shield) | 87.6 ± 4.8 | 61.8 ± 16.1 | 2.04 ± 1.80 | 0.0 ± 0.0 | 42.6 | **42.6** | 0.0 |
| **E5c** | Constrained PPO + Safety Shield | 83.0 ± 7.6 | 74.6 ± 23.1 | 0.47 ± 0.58 | 0.0 ± 0.0 | 39.2 | **0.0** | 39.2 |
| **E6** | Full RAMRL CISHA-SAGIN (CTDE + Lag + Shield) | 84.0 ± 6.8 | 73.5 ± 22.4 | 0.47 ± 0.58 | 0.0 ± 0.0 | 37.2 | **0.0** | 37.2 |
