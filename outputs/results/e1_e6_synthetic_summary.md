# E1–E6 Synthetic Demo Results

> **Disclaimer:** SYNTHETIC/ILLUSTRATIVE DEMO RESULTS ONLY. Not measured NS-3 simulation or Raspberry Pi hardware results. Paper Table VI entries remain TBD until hardware/NS-3 experiments run.

| Config | Description | Precision | Recall | F1 | FPR (%) | PDR (%) | Latency (ms) | T_rec (steps) | U_q (%) | Shield Blocks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 | Conventional routing (no defense) | – | – | – | – | 75.50 | 97.50 | – | 0.00 | 0 |
| E2 | K-means + XGBoost | 0.8540 | 1.0000 | 0.9212 | 5.44 | – | – | – | – | – |
| E3 | XGBoost (calibrated) + Isolation Forest | 0.8319 | 1.0000 | 0.9082 | 6.43 | – | – | – | – | – |
| E4 | Hybrid coordination + deterministic rules + shield | 0.8319 | 1.0000 | 0.9082 | 6.43 | 93.00 | 45.50 | 1.80 | 0.00 | 0 |
| E5 | Hybrid coordination + PPO + safety shield | 0.8319 | 1.0000 | 0.9082 | 6.43 | 92.00 | 44.50 | 1.10 | 0.00 | 27 |
| E6 | Complete CISHA-SAGIN (synthetic demo) | 0.8465 | 1.0000 | 0.9169 | 5.77 | 92.00 | 44.50 | 1.10 | 0.00 | 27 |

## Open-Set Unseen Attack Recall (Synthetic Held-Out Family)

- Unseen test rows: `151`
- XGBoost only: `100.00%`
- Isolation Forest only: `20.53%`
- Union (XGBoost OR Isolation Forest): `100.00%`

## Reproducibility Metadata (R10)

- Seed: `42`
- Classifier backend: `{'E2': 'sklearn_hist_gb_fallback', 'E3': 'sklearn_hist_gb_fallback'}`
- Splits (rows): `{'train': 1200, 'val': 400, 'test': 800}`
- Splits (scenarios): `{'train': 15, 'val': 5, 'test': 10}`
- Thresholds: `{'xgb_e2_tau_c': 0.32, 'xgb_e3_tau_c': 0.34, 'isolation_forest_tau_a': 0.6712, 'risk_tau_low': 0.35, 'risk_tau_high': 0.65}`
