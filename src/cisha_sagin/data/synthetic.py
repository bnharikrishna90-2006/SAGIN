"""SYNTHETIC SAGIN multi-UAV telemetry generator for reproducible demo & testing.

IMPORTANT:
    All rows produced by this module are SYNTHETIC/ILLUSTRATIVE data designed to
    exercise the CISHA-SAGIN pipeline end-to-end (including benign congestion vs.
    malicious behavior and held-out unseen attack families). They are NOT measured
    NS-3 simulations or Raspberry Pi hardware traces.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd


KNOWN_ATTACK_FAMILIES = ("ddos_flood", "blackhole_relay", "wormhole_delay")
UNSEEN_ATTACK_FAMILIES = ("unseen_stealth_route_poison",)


def generate_synthetic_sagin_dataset(
    n_scenarios: int = 30,
    steps_per_scenario: int = 80,
    seed: int = 42,
    include_unseen_attack_in_test: bool = True,
    include_congestion_scenarios: bool = True,
) -> pd.DataFrame:
    """Generate scenario-grouped synthetic telemetry matching Section V-A schema."""
    rng = np.random.default_rng(seed)
    nodes = [f"uav-{i}" for i in range(1, 7)]
    gateways = ["gw-1", "cmd-1"]

    rows: List[dict] = []
    n_unseen = max(3, n_scenarios // 6) if include_unseen_attack_in_test else 0
    n_congestion = max(4, n_scenarios // 5) if include_congestion_scenarios else 0

    for sc_idx in range(n_scenarios):
        scenario_id = f"sim_{sc_idx:03d}"
        if sc_idx < n_unseen:
            scenario_mode = "unseen_attack"
        elif sc_idx < n_unseen + n_congestion:
            scenario_mode = "congestion"
        elif sc_idx % 2 == 0:
            scenario_mode = "known_attack"
        else:
            scenario_mode = "benign"

        attack_family = (
            UNSEEN_ATTACK_FAMILIES[sc_idx % len(UNSEEN_ATTACK_FAMILIES)]
            if scenario_mode == "unseen_attack"
            else KNOWN_ATTACK_FAMILIES[sc_idx % len(KNOWN_ATTACK_FAMILIES)]
            if scenario_mode == "known_attack"
            else "benign_congestion"
            if scenario_mode == "congestion"
            else "benign"
        )

        # Attack or congestion episode window within the scenario
        onset = int(rng.integers(steps_per_scenario // 4, steps_per_scenario // 2))
        duration = int(rng.integers(steps_per_scenario // 4, steps_per_scenario // 2))
        end = min(steps_per_scenario, onset + duration)
        battery_level = float(rng.uniform(72.0, 98.0))
        suspect_node = str(rng.choice(nodes))

        for t in range(steps_per_scenario):
            src = suspect_node if (onset <= t < end and scenario_mode != "benign") else str(rng.choice(nodes))
            dst = str(rng.choice(gateways + [n for n in nodes if n != src]))
            battery_level = max(5.0, battery_level - float(rng.uniform(0.05, 0.2)))

            # Baseline benign telemetry
            packetcount = float(np.clip(rng.normal(120.0, 18.0), 10.0, 5000.0))
            latency = float(np.clip(rng.normal(28.0, 6.0), 5.0, 2000.0))
            throughput = float(np.clip(rng.normal(14.5, 2.0), 0.1, 100.0))
            packetlossrate = float(np.clip(rng.normal(0.025, 0.012), 0.0, 1.0))
            hopcount = float(np.clip(rng.choice([1, 2, 3], p=[0.25, 0.55, 0.20]), 1.0, 12.0))
            rssi = float(np.clip(rng.normal(-62.0, 5.0), -110.0, -25.0))
            attack = 0
            anomaly = 0
            row_family = "benign"

            if onset <= t < end:
                if scenario_mode == "congestion":
                    # Benign link degradation: high latency & loss, weaker RSSI, NOT an attack
                    latency = float(np.clip(rng.normal(88.0, 14.0), 20.0, 500.0))
                    packetlossrate = float(np.clip(rng.normal(0.16, 0.04), 0.0, 1.0))
                    throughput = float(np.clip(rng.normal(7.2, 1.5), 0.1, 100.0))
                    rssi = float(np.clip(rng.normal(-82.0, 4.5), -115.0, -35.0))
                    packetcount = float(np.clip(rng.normal(165.0, 25.0), 10.0, 5000.0))
                    row_family = "benign_congestion"
                elif scenario_mode == "known_attack":
                    attack = 1
                    anomaly = 1
                    row_family = attack_family
                    if attack_family == "ddos_flood":
                        packetcount = float(np.clip(rng.normal(780.0, 95.0), 200.0, 5000.0))
                        latency = float(np.clip(rng.normal(145.0, 22.0), 40.0, 1000.0))
                        throughput = float(np.clip(rng.normal(3.8, 1.2), 0.1, 100.0))
                        packetlossrate = float(np.clip(rng.normal(0.42, 0.09), 0.05, 1.0))
                    elif attack_family == "blackhole_relay":
                        packetcount = float(np.clip(rng.normal(135.0, 20.0), 10.0, 5000.0))
                        packetlossrate = float(np.clip(rng.normal(0.76, 0.08), 0.3, 1.0))
                        throughput = float(np.clip(rng.normal(1.6, 0.6), 0.1, 100.0))
                        latency = float(np.clip(rng.normal(115.0, 18.0), 30.0, 1000.0))
                        hopcount = float(np.clip(rng.choice([2, 3, 4], p=[0.2, 0.4, 0.4]), 1.0, 12.0))
                    elif attack_family == "wormhole_delay":
                        hopcount = float(np.clip(rng.choice([5, 6, 7], p=[0.35, 0.45, 0.2]), 1.0, 12.0))
                        latency = float(np.clip(rng.normal(210.0, 28.0), 80.0, 1200.0))
                        rssi = float(np.clip(rng.normal(-48.0, 3.0), -110.0, -25.0))
                        packetlossrate = float(np.clip(rng.normal(0.28, 0.06), 0.05, 1.0))
                elif scenario_mode == "unseen_attack":
                    # Out-of-distribution signature (stealthy route/battery-drain combo)
                    # Designed so a known-attack classifier may under-score it while
                    # open-set Isolation Forest flags its unusual joint feature pattern.
                    attack = 1
                    anomaly = 1
                    row_family = attack_family
                    packetcount = float(np.clip(rng.normal(38.0, 7.0), 1.0, 5000.0))
                    hopcount = float(np.clip(rng.choice([8, 9, 10], p=[0.3, 0.5, 0.2]), 1.0, 12.0))
                    latency = float(np.clip(rng.normal(32.0, 5.0), 5.0, 1000.0))
                    throughput = float(np.clip(rng.normal(36.0, 4.0), 0.1, 100.0))
                    packetlossrate = float(np.clip(rng.normal(0.06, 0.02), 0.0, 1.0))
                    rssi = float(np.clip(rng.normal(-98.0, 3.5), -120.0, -25.0))
                    battery_level = max(5.0, battery_level - 0.8)

            rows.append(
                {
                    "scenario_id": scenario_id,
                    "timestamp": float(t),
                    "source": src,
                    "target": dst,
                    "packetcount": round(packetcount, 3),
                    "latency": round(latency, 3),
                    "throughput": round(throughput, 3),
                    "packetlossrate": round(packetlossrate, 4),
                    "hopcount": hopcount,
                    "rssi": round(rssi, 3),
                    "battery": round(battery_level, 3),
                    "attack": attack,
                    "anomaly": anomaly,
                    "attack_family": row_family,
                    "data_origin": "SYNTHETIC_DEMO",
                }
            )

    return pd.DataFrame(rows)
