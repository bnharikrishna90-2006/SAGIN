# Data Directory

This repository does **not** ship measured NS-3 or Raspberry Pi datasets. All built-in experiments generate clearly labeled **synthetic/illustrative** telemetry via `src/cisha_sagin/data/synthetic.py` for end-to-end verification and reproducibility.

## Expected CSV Schema (Section V-A)

| Column | Type | Valid Range | Role |
|---|---|---|---|
| `scenario_id` | string | non-empty | Grouping key for leakage-free split (NOT a feature) |
| `timestamp` | float | >= 0 | Freshness / staleness calculation |
| `source` | string | non-empty | Route/provenance identifier (NOT a feature) |
| `target` | string | non-empty | Route identifier (NOT a feature) |
| `packetcount` | float | `[0, 1e9]` | Predictive feature |
| `latency` | float | `[0, 60000]` ms | Predictive feature |
| `throughput` | float | `[0, 1e9]` Mbps | Predictive feature |
| `packetlossrate` | float | `[0, 1]` | Predictive feature |
| `hopcount` | float | `[0, 64]` | Predictive feature |
| `rssi` | float | `[-140, 20]` dBm | Predictive feature |
| `battery` | float | `[0, 100]` % | Predictive feature |
| `attack` | int | `0` or `1` | Ground-truth binary label |
| `anomaly` | int | `0` or `1` | Optional anomaly indicator |
| `attack_family` | string | e.g. `benign`, `benign_congestion`, `unseen_*` | Diagnostic / open-set evaluation |

Place raw local NS-3 or Raspberry Pi CSV dumps under `data/raw/` (git-ignored automatically).
