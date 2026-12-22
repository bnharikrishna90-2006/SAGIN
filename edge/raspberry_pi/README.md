# Raspberry Pi 4-Node Prototype Harness

> **Status:** Edge agent & deployment templates ready for staged hardware validation. No Raspberry Pi hardware measurements have been recorded yet, so Table VI edge/energy columns remain `TBD`.

## Topology (4-Node Prototype)
1. **Node 0 (`gs-1`):** Ground station / incident receiver & experiment logger
2. **Node 1 (`cmd-1`):** Primary commander + Digital Twin + Safety Shield
3. **Node 2 (`coord-1`):** Standby coordinator / eligible failover successor
4. **Node 3 (`pi-uav-1`):** Mobile/relay UAV telemetry sender & local detector

## Quick Dry Run (works on laptop or Pi)
```bash
PYTHONPATH=src python3 edge/raspberry_pi/edge_node.py --node-id pi-uav-1 --dry-run
```

## Notes for Measured Hardware Runs
- Synchronize clocks across all Pis with NTP/chrony before enabling tight `max_clock_skew_sec`.
- Measure wall-power draw with an inline USB-C power meter to fill Table VI Energy metrics.
- Provision unique per-node keys out-of-band (never commit keys into git).
