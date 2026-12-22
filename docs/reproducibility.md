# Reproducibility Guide & Pending Experiments (Table VI)

## Reproducing All Local Verification Artifacts

```bash
python3 -m pip install -e ".[dev]"
pytest -v
python3 scripts/verify_worked_calculations.py
python3 scripts/run_demo.py
python3 scripts/run_experiments.py
python3 scripts/generate_figures.py
```

Or via `Makefile`:

```bash
make all
```

## Leakage Prevention
- Identifiers (`source`, `target`, `scenario_id`, `timestamp`) are **excluded** from model input features by default.
- Train/validation/test splits are performed **strictly by `scenario_id`** via `split_by_group`.
- `MinMaxScalerCustom` and `RobustScalerCustom` are fitted **only on the training split**.
- Held-out `unseen_*` attack scenarios appear **only in the test split** to test open-set detection honestly.

## Scientific Honesty: Synthetic vs. Measured Results

Paper **Table VI** explicitly separates:
- `†` — Synthetic illustrative values derived from the worked example confusion matrix (`TP=449, TN=1330, FP=5, FN=16`).
- `TBD` — Measured values pending **NS-3** and **4-node Raspberry Pi** runs.

Checklist before replacing any `TBD` cell:
- [ ] Run NS-3 scenarios (`simulations/ns3/cisha_sagin_uav.cc`) across multiple seeds with `WifiPhy` RSSI and `BasicEnergySource` enabled.
- [ ] Implement packet-dropping blackhole routing hook in NS-3.
- [ ] Execute E1–E6 on the 4-node Raspberry Pi prototype (`edge/raspberry_pi/edge_node.py`) with NTP clock sync and inline power meter logging.
- [ ] Report confidence intervals / multi-seed variance, held-out unseen attack metrics, and edge CPU/RAM/energy measurements.
