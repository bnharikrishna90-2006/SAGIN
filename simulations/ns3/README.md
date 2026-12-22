# NS-3 Multi-UAV SAGIN Simulation Harness

> **Status:** Reference C++ script included for NS-3 (3.38+). It has **not** been compiled or executed in the development environment because NS-3 is not installed locally. All current benchmark numbers in `outputs/results/` come from the Python synthetic demo generator, not from NS-3.

## Running in NS-3

1. Copy `cisha_sagin_uav.cc` into your NS-3 `scratch/` directory:
   ```bash
   cp simulations/ns3/cisha_sagin_uav.cc /path/to/ns-3/scratch/
   ```
2. Build and run each scenario mode:
   ```bash
   cd /path/to/ns-3
   ./ns3 run "scratch/cisha_sagin_uav --scenarioId=ns3_benign_01 --attackMode=none --seed=42 --csvOut=ns3_benign_01.csv"
   ./ns3 run "scratch/cisha_sagin_uav --scenarioId=ns3_flood_01 --attackMode=flooding --seed=43 --csvOut=ns3_flood_01.csv"
   ./ns3 run "scratch/cisha_sagin_uav --scenarioId=ns3_cong_01 --attackMode=congestion --seed=44 --csvOut=ns3_cong_01.csv"
   ```
3. Combine CSV outputs under `data/raw/` and pass them through `cisha_sagin.data.preprocessing.validate_and_clean_telemetry` and `split_by_group(..., group_col="scenario_id")` to avoid episode leakage.

## Notes for Real Experimental Validation (Table VI)
- The placeholder `-65.0` RSSI and `85.0` battery columns should be connected to NS-3 `WifiPhy` signal-strength traces and `BasicEnergySource` models before reporting measured Table VI values.
- Implement custom packet-dropping `Ipv4RoutingProtocol` hooks or MAC-layer blackhole callbacks for measured `blackhole` traces.
- Keep `attack_mode=congestion` labeled `attack=0` so false-positive rate under benign link degradation is evaluated honestly.
