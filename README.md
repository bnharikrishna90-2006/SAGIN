# CISHA-SAGIN

**A Risk-Aware Cyber-Immune Framework for Self-Healing Multi-UAV Space–Air–Ground Integrated Networks Using Open-Set Threat Detection and Constrained Reinforcement Learning**

[![CI](https://github.com/bnharikrishna90-2006/SAGIN/actions/workflows/ci.yml/badge.svg)](https://github.com/bnharikrishna90-2006/SAGIN/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> **Scientific Honesty Notice:** All datasets, E1–E6 benchmark runs, and companion plots in this repository are **synthetic/illustrative demonstrations** designed to verify mathematical equations, security invariants, and end-to-end reproducibility. They are **not** measured NS-3 simulation or Raspberry Pi hardware results. Pending Table VI experimental cells remain marked `TBD` until real NS-3 and 4-node Raspberry Pi runs are completed.

---

## Architecture Overview

```mermaid
flowchart LR
    T["Telemetry & Control Msg"] --> SEC["Stage 0: Message Security\nHMAC-SHA256 / AES-GCM\nFreshness, Replay, Epoch, RBAC"]
    SEC -- "Valid" --> PRE["Stage 1: Preprocessing\nR1 Validation, Eq. 8–9\nScenario-Group Split"]
    SEC -- "Invalid" --> HR["Hard Security Reject\n(Bypasses Risk R!)"]
    PRE --> DET["Stage 2: Hybrid Detection\nK-Means (Eq. 10)\nXGBoost (Eq. 11–14)\nIsolation Forest (Eq. 15–16)"]
    DET --> RISK["Stage 3: Risk Fusion\n3-Term (Eq. 17) / 4-Term (Eq. 18)\nDigital Twin Routing"]
    RISK --> REC["Stage 4: Constrained PPO\n+ Independent Safety Shield (R7)"]
    REC --> VER["Stage 5: Verify-Before-Isolate\nAlgorithm 1 (R8)\n+ Ground Report (R9)"]
    DET -- "Unfamiliar" --> BUF["Protected Incident Buffer\n& Signed Model Registry"]
```

Detailed diagrams (hierarchical topology, Algorithm 1 loop, commander failover sequence) are in [docs/architecture.md](docs/architecture.md).

## What Is Implemented

| Component | Paper Reference | Module |
|---|---|---|
| Dynamic SAGIN graph & domain models | Sec. III-A, Eq. 1–3, Table I | `src/cisha_sagin/models.py` |
| Authenticated messaging (`HMAC-SHA256` + optional `AES-GCM`), replay/freshness, key rotation/revocation, epoch checks | Sec. IV-D, R4–R5 | `src/cisha_sagin/security/messaging.py` |
| Role-Based Authorization Matrix (exact encoding) | Table IV, Sec. IV-E, R6 | `src/cisha_sagin/security/rbac.py` |
| Telemetry validation, Min-Max / Robust scaling, leakage-free scenario splitting | Sec. V-A, Eq. 8–9, R1, R10 | `src/cisha_sagin/data/preprocessing.py` |
| Synthetic multi-UAV telemetry generator (benign, congestion, known, unseen attacks) | Sec. V-A, demo | `src/cisha_sagin/data/synthetic.py` |
| K-means network-state clustering + elbow/silhouette/PCA + single-iteration verifier | Sec. V-C, Eq. 10, Fig. 3–4 | `src/cisha_sagin/detection/clustering.py` |
| XGBoost supervised classifier (with Platt/isotonic calibration, threshold tuning, and honest `HistGradientBoostingClassifier` fallback when `libomp` is absent) | Sec. V-D, Eq. 11–14, R2 | `src/cisha_sagin/detection/xgb_classifier.py` |
| Isolation Forest open-set anomaly detector + exact `H(k)`, `c(n)`, `s_a(x)` helpers | Sec. V-E, Eq. 15–16, R3 | `src/cisha_sagin/detection/anomaly.py` |
| Protected incident buffer & SHA-256/HMAC-signed model registry with rollback | Sec. IV-F | `src/cisha_sagin/detection/adaptation.py` |
| Three-term & four-term risk fusion with hard-reject bypass | Sec. V-F, Eq. 17–19 | `src/cisha_sagin/risk/fusion.py` |
| Digital-twin state verification, staleness tracking, and trust-aware Dijkstra routing | Sec. IV-B | `src/cisha_sagin/risk/digital_twin.py` |
| Hierarchical commander failover, verified state transfer, split-brain quorum guard, fallback mode | Sec. IV-C, Eq. 4–7 | `src/cisha_sagin/coordination/failover.py` |
| Constrained PPO (pure NumPy, exact clipped surrogate) + MDP recovery environment | Sec. VI-E.9 | `src/cisha_sagin/recovery/ppo.py`, `env.py` |
| Independent Safety Shield + E4 deterministic baseline policy | R7, Table V | `src/cisha_sagin/recovery/safety_shield.py` |
| Verify-Before-Isolate self-healing loop + separated device recovery (restricted rejoin) | Algorithm 1, Sec. VI-B, R8–R9 | `src/cisha_sagin/recovery/healing.py` |
| All evaluation metrics (Precision, Recall, FPR, Accuracy, F1, MCC, Macro-F1, ECE, PDR, latency, `T_rec`, `U_q`, `ΔX`) | Sec. VI-D, Eq. 20–25 | `src/cisha_sagin/evaluation/metrics.py` |
| All 10 worked calculations automated audit | Sec. VI-E | `src/cisha_sagin/evaluation/worked_calculations.py` |
| Progressive E1–E6 synthetic ablation runner | Table V, R10 | `src/cisha_sagin/evaluation/experiments.py` |
| Paper-companion figures generator (Figs. 3–9 + E1–E6 ablation) | Figs. 3–9 | `src/cisha_sagin/visualization/plots.py` |
| NS-3 C++ simulation scenario (uncompiled reference; NS-3 not installed locally) | Sec. IV-A, VII-B | `simulations/ns3/cisha_sagin_uav.cc` |
| Raspberry Pi 4-node edge agent + systemd service (dry-run verified off-Pi) | Sec. VII-A/B | `edge/raspberry_pi/edge_node.py` |

## Quickstart

```bash
git clone https://github.com/bnharikrishna90-2006/SAGIN.git
cd SAGIN
python3 -m pip install -e ".[dev]"

# Optional extras:
#   pip install -e ".[crypto]"   # Enables AES-GCM via cryptography package
#   pip install -e ".[pi]"       # Enables psutil RSS measurement on Raspberry Pi

# Run tests, worked calculations audit, end-to-end demo, E1–E6 suite, and figures
pytest -v
python3 scripts/verify_worked_calculations.py
python3 scripts/run_demo.py
python3 scripts/run_experiments.py
python3 scripts/generate_figures.py
python3 edge/raspberry_pi/edge_node.py --node-id pi-uav-1 --dry-run
```

Shortcut via `Makefile`:

```bash
make all
```

Or via Docker Compose:

```bash
docker compose up --build cisha-experiments
```

> **macOS note:** If `xgboost` reports a missing `libomp.dylib`, run `brew install libomp`. Until then, `XGBAttackDetector(backend="auto")` emits a `RuntimeWarning`, transparently uses `sklearn.ensemble.HistGradientBoostingClassifier`, and logs the exact backend name in `outputs/results/e1_e6_synthetic_results.json`. Ubuntu CI runs native `xgboost`.

## Verification Results

- **Test suite (`pytest -v`):** `20 passed` covering R1–R10, Table III threats, Table IV RBAC matrix, Algorithm 1, commander failover, split-brain quorum guard, digital-twin staleness, safety shield invariants, PPO clipped objective, E1–E6 pipeline, and Raspberry Pi edge agent dry run.
- **Section VI-E Worked Calculations Audit:** `45/45 passed` — saved in [outputs/results/worked_calculations_audit.json](outputs/results/worked_calculations_audit.json).
  - *Transparency note on Calculation 5e:* Plugging the paper's exact `n = 256` values into `E[h] = -c(256) * log2(0.53)` yields **`9.3835`**, whereas the source PDF prints `9.31` (minor rounding difference in the text). Our implementation preserves the exact mathematical formula.

## Synthetic Demo E1–E6 Summary

Generated with `seed=42`, stratified leakage-free `scenario_id` splits (`15 train / 5 val / 10 test` scenarios, `2400` synthetic rows; classifier backend recorded locally as `sklearn_hist_gb_fallback`). Full JSON & Markdown outputs live in [outputs/results/e1_e6_synthetic_summary.md](outputs/results/e1_e6_synthetic_summary.md).

| Config | Description | Precision | Recall | F1 | FPR (%) | PDR (%) | Latency (ms) | `T_rec` (steps) | `U_q` (%) | Shield Blocks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E1** | Conventional routing (no defense) | – | – | – | – | 75.50 | 97.50 | – | 0.00 | 0 |
| **E2** | K-means + XGBoost | 0.8540 | 1.0000 | 0.9212 | 5.44 | – | – | – | – | – |
| **E3** | XGBoost (calibrated) + Isolation Forest | 0.8319 | 1.0000 | 0.9082 | 6.43 | – | – | – | – | – |
| **E4** | Hybrid coordination + deterministic rules + shield | 0.8319 | 1.0000 | 0.9082 | 6.43 | 93.00 | 45.50 | 1.80 | 0.00 | 0 |
| **E5** | Hybrid coordination + PPO + safety shield | 0.8319 | 1.0000 | 0.9082 | 6.43 | 92.00 | 44.50 | 1.10 | 0.00 | 27 |
| **E6** | Complete CISHA-SAGIN (synthetic demo) | 0.8465 | 1.0000 | 0.9169 | 5.77 | 92.00 | 44.50 | 1.10 | 0.00 | 27 |

### Paper Table VI Status (Measured Experiments)

| Config | Precision | Recall | F1 | FPR (%) | PDR (%) | Latency (ms) | `T_rec` (s) | `U_q` (%) | CPU / Energy |
|---|---|---|---|---|---|---|---|---|---|
| E1 Conventional routing | – | – | – | – | TBD | TBD | – | – | TBD |
| E2 K-means + XGBoost | `0.9890†` | `0.9656†` | `0.9771†` | `0.37†` | TBD | TBD | – | – | TBD |
| E3 + Isolation Forest + calibration | TBD | TBD | TBD | TBD | TBD | TBD | – | – | TBD |
| E4 Hybrid + deterministic rules | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| E5 Hybrid + PPO + shield | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| E6 Complete CISHA-SAGIN | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

*`†` = Synthetic illustrative value from the paper's Fig. 6 confusion matrix (`TP=449, TN=1330, FP=5, FN=16`). `TBD` = Pending NS-3 and 4-node Raspberry Pi experiments.*

## RAMRL-CMDP Reinforcement Learning Paper Package

Full multi-agent constrained PPO-Lagrangian extension (`src/cisha_sagin/recovery/ramrl.py`, `scripts/run_rl_study.py`):

- **Compiled PDF:** [paper/CISHA_SAGIN_RL_Complete.pdf](paper/CISHA_SAGIN_RL_Complete.pdf) (4 pages)
- **Markdown manuscript:** [paper/CISHA_SAGIN_RL_COMPLETE.md](paper/CISHA_SAGIN_RL_COMPLETE.md)
- **Overleaf / IEEEtran LaTeX:** [paper/cisha_sagin_rl_enhanced.tex](paper/cisha_sagin_rl_enhanced.tex)
- **Results (5 seeds, synthetic CMDP):** [outputs/results/rl_study_summary.md](outputs/results/rl_study_summary.md) · **Worked RL math (9/9):** [outputs/results/rl_worked_calculations.json](outputs/results/rl_worked_calculations.json)

| Multi-Seed Learning Curves (Fig. 10) | E1 vs E4 vs E5a–c vs E6 Ablation (Fig. 11) |
|---|---|
| ![Fig 10](outputs/figures/rl_learning_curves.png) | ![Fig 11](outputs/figures/rl_ablation_comparison.png) |

| E6 Action Distribution (Fig. 12) | Worked PPO Clipping (Fig. 13) |
|---|---|
| ![Fig 12](outputs/figures/rl_action_distribution.png) | ![Fig 13](outputs/figures/rl_worked_example.png) |

## Generated Companion Figures (Synthetic)

| K-Means Network-State Clustering (Fig. 3) | Known-Attack Metrics (Fig. 6) |
|---|---|
| ![Fig 3](outputs/figures/fig3_kmeans_clustering.png) | ![Fig 6](outputs/figures/fig6_classifier_metrics.png) |

| Open-Set Complementarity (Fig. 7) | Three-Term Risk Fusion (Fig. 8) |
|---|---|
| ![Fig 7](outputs/figures/fig7_open_set_complementarity.png) | ![Fig 8](outputs/figures/fig8_risk_fusion_three_term.png) |

| Four-Term Risk Fusion (Fig. 9) | E1–E6 Synthetic Ablation |
|---|---|
| ![Fig 9](outputs/figures/fig9_risk_fusion_four_term.png) | ![E1-E6](outputs/figures/e1_e6_synthetic_ablation.png) |

Additional plots: [fig4_cluster_attack_rate.png](outputs/figures/fig4_cluster_attack_rate.png) and [fig5_xgboost_objective.png](outputs/figures/fig5_xgboost_objective.png).

## Repository Structure

```text
SAGIN/
├── .github/workflows/ci.yml       # GitHub Actions CI (Python 3.11 & 3.12)
├── configs/default.yaml           # Initial weights, thresholds, seeds, model params
├── data/README.md                 # Expected telemetry CSV schema & raw dump guidance
├── docs/                          # Architecture, R1–R10 matrix, threat model, reproducibility, refs
├── edge/raspberry_pi/             # 4-node Pi edge agent, config example, systemd unit
├── outputs/
│   ├── figures/                   # Generated synthetic companion PNG plots
│   └── results/                   # Worked calculation audit JSON & E1–E6 summaries
├── scripts/                       # CLI entrypoints (verify, demo, experiments, figures)
├── simulations/ns3/               # NS-3 C++ reference simulation script & guide
├── src/cisha_sagin/               # Installable Python package
│   ├── coordination/              # Commander failover & verified state transfer
│   ├── data/                      # Validation, scaling, group splitting, synthetic generator
│   ├── detection/                 # K-means, XGBoost, Isolation Forest, secure adaptation
│   ├── evaluation/                # Metrics, worked calculations, E1–E6 runner
│   ├── recovery/                  # MDP env, PPO, safety shield, Algorithm 1 healing
│   ├── risk/                      # Risk fusion (3/4-term) & Digital Twin routing
│   ├── security/                  # HMAC-SHA256 / optional AES-GCM messaging & Table IV RBAC
│   └── visualization/             # Matplotlib figure generators
├── tests/                         # 20 unit & integration tests
├── CITATION.cff
├── CONTRIBUTING.md
├── Dockerfile
├── docker-compose.yml
├── LICENSE                        # MIT License
├── Makefile
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
└── SECURITY.md
```

## Documentation

- [Architecture & Mermaid Diagrams](docs/architecture.md)
- [Requirements Verification Matrix (Table II: R1–R10)](docs/requirements_matrix.md)
- [Threat Model & RBAC Enforcement (Tables III & IV)](docs/threat_model.md)
- [Reproducibility Guide & Pending Table VI Checklist](docs/reproducibility.md)
- [References](docs/references.md)
- [Contributing](CONTRIBUTING.md) | [Security Policy](SECURITY.md)

## License & Citation

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for software citation metadata.
