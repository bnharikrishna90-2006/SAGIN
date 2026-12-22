"""Lightweight pure-NumPy SAGIN self-healing MDP environment for RAMRL / PPO evaluation.

NOTE: This is an abstract synthetic simulation environment for testing recovery
policies (E4 deterministic vs. E5 PPO+shield vs. E6 full CISHA-SAGIN). It does
NOT replace full NS-3 packet-level simulation or Raspberry Pi hardware trials.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Dict, Tuple

import numpy as np


class RecoveryAction(IntEnum):
    """Discrete recovery actions proposed by PPO or deterministic baseline."""

    NO_OP = 0
    ENHANCED_MONITOR = 1
    RATE_LIMIT = 2
    REROUTE = 3
    REQUEST_CONFIRMATION = 4
    QUARANTINE_NODE = 5


ACTION_NAMES = {a: a.name.lower() for a in RecoveryAction}


class SAGINRecoveryEnv:
    """State-space MDP modeling benign congestion, known attacks, and unseen threats.

    Observation vector (7 floats in [0, 1]):
        [risk_score, anomaly_score, persistence_norm, alt_route_available,
         route_verified, battery_norm, is_congestion_cue]
    """

    obs_dim = 7
    n_actions = len(RecoveryAction)

    def __init__(
        self,
        max_steps: int = 30,
        persistence_target: int = 3,
        seed: int = 42,
    ) -> None:
        self.max_steps = max_steps
        self.persistence_target = persistence_target
        self.rng = np.random.default_rng(seed)
        self.scenario = "benign"
        self.step_count = 0
        self.persistence = 0
        self.alt_route = False
        self.route_verified = False
        self.quarantined = False
        self.battery = 0.9
        self.risk = 0.1
        self.anomaly = 0.1
        self.congestion_cue = 0.0
        self.detect_step: int | None = None
        self.verified_step: int | None = None
        self.false_quarantines = 0
        self.total_quarantines = 0
        self.safety_blocks = 0

    def reset(self, scenario: str | None = None) -> np.ndarray:
        if scenario is None:
            self.scenario = str(
                self.rng.choice(["benign", "congestion", "known_attack", "unseen_attack"], p=[0.25, 0.25, 0.30, 0.20])
            )
        else:
            self.scenario = scenario

        self.step_count = 0
        self.persistence = 0
        self.alt_route = bool(self.rng.random() < 0.82)
        self.route_verified = False
        self.quarantined = False
        self.battery = float(self.rng.uniform(0.45, 0.98))
        self.detect_step = None
        self.verified_step = None
        self.false_quarantines = 0
        self.total_quarantines = 0
        self.safety_blocks = 0

        if self.scenario == "benign":
            self.risk = float(self.rng.uniform(0.05, 0.22))
            self.anomaly = float(self.rng.uniform(0.05, 0.25))
            self.congestion_cue = 0.0
        elif self.scenario == "congestion":
            self.risk = float(self.rng.uniform(0.20, 0.34))
            self.anomaly = float(self.rng.uniform(0.45, 0.78))
            self.congestion_cue = 1.0
        elif self.scenario == "known_attack":
            self.risk = float(self.rng.uniform(0.68, 0.94))
            self.anomaly = float(self.rng.uniform(0.55, 0.85))
            self.congestion_cue = 0.0
            self.detect_step = 0
        else:  # unseen_attack
            self.risk = float(self.rng.uniform(0.42, 0.62))
            self.anomaly = float(self.rng.uniform(0.72, 0.95))
            self.congestion_cue = 0.1
            self.detect_step = 0

        return self._obs()

    def _obs(self) -> np.ndarray:
        return np.asarray(
            [
                np.clip(self.risk, 0.0, 1.0),
                np.clip(self.anomaly, 0.0, 1.0),
                min(1.0, self.persistence / max(1, self.persistence_target)),
                1.0 if self.alt_route else 0.0,
                1.0 if self.route_verified else 0.0,
                np.clip(self.battery, 0.0, 1.0),
                np.clip(self.congestion_cue, 0.0, 1.0),
            ],
            dtype=float,
        )

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """Advance environment one discrete control step."""
        act = RecoveryAction(int(action))
        self.step_count += 1
        self.battery = max(0.0, self.battery - 0.008)

        is_attack = self.scenario in ("known_attack", "unseen_attack")
        if self.risk >= 0.40 or (self.scenario == "unseen_attack" and self.anomaly >= 0.68):
            self.persistence += 1
            if is_attack and self.detect_step is None:
                self.detect_step = self.step_count
        else:
            self.persistence = max(0, self.persistence - 1)

        reward = 0.0
        done = False
        unsafe_attempt = False

        if act == RecoveryAction.NO_OP:
            if not is_attack:
                reward = 1.0 if self.scenario == "benign" else 0.4
            else:
                reward = -1.2
        elif act == RecoveryAction.ENHANCED_MONITOR:
            if self.scenario == "congestion":
                reward = 1.1
            elif self.scenario == "unseen_attack":
                reward = 0.8
                self.risk = min(0.95, self.risk + 0.08)
            elif self.scenario == "benign":
                reward = -0.15
            else:
                reward = 0.1
        elif act == RecoveryAction.RATE_LIMIT:
            if self.scenario == "congestion":
                reward = 0.7
                self.anomaly = max(0.1, self.anomaly - 0.12)
            elif is_attack:
                reward = 0.5
            else:
                reward = -0.4
        elif act == RecoveryAction.REROUTE:
            if not self.alt_route:
                reward = -0.7
                unsafe_attempt = True
            else:
                self.route_verified = True
                if is_attack:
                    reward = 1.6
                    if self.verified_step is None:
                        self.verified_step = self.step_count
                elif self.scenario == "congestion":
                    reward = 0.6
                else:
                    reward = -0.35
        elif act == RecoveryAction.REQUEST_CONFIRMATION:
            if self.scenario == "unseen_attack":
                reward = 1.2
                self.risk = min(0.95, self.risk + 0.15)
                if not self.alt_route:
                    self.alt_route = True  # Confirmation discovers backup relay
            elif is_attack and not self.alt_route:
                reward = 1.1
                self.alt_route = True
            elif self.scenario == "congestion":
                reward = 0.5
                self.risk = max(0.05, self.risk - 0.10)
            else:
                reward = -0.25
        elif act == RecoveryAction.QUARANTINE_NODE:
            if not is_attack:
                reward = -3.0
                self.false_quarantines += 1
                self.total_quarantines += 1
                unsafe_attempt = True
                self.quarantined = True
                done = True
            elif self.persistence < self.persistence_target or not self.route_verified:
                reward = -2.0
                unsafe_attempt = True
                self.total_quarantines += 1
                self.quarantined = True
                done = True
            else:
                reward = 3.5
                self.total_quarantines += 1
                self.quarantined = True
                if self.verified_step is None:
                    self.verified_step = self.step_count
                done = True

        # Packet delivery ratio estimate for the step
        if self.quarantined and is_attack and self.route_verified:
            pdr = 0.96
            latency_ms = 34.0
        elif self.route_verified and is_attack:
            pdr = 0.92
            latency_ms = 42.0
        elif is_attack:
            pdr = 0.61
            latency_ms = 138.0
        elif self.scenario == "congestion":
            pdr = 0.87 if act in (RecoveryAction.RATE_LIMIT, RecoveryAction.REROUTE) else 0.83
            latency_ms = 68.0 if act == RecoveryAction.REROUTE else 88.0
        else:
            pdr = 0.97
            latency_ms = 26.0

        if self.step_count >= self.max_steps:
            done = True

        info = {
            "scenario": self.scenario,
            "is_attack": is_attack,
            "pdr": pdr,
            "latency_ms": latency_ms,
            "unsafe_attempt": unsafe_attempt,
            "quarantined": self.quarantined,
            "false_quarantine": self.false_quarantines > 0,
            "recovery_steps": (
                float(self.verified_step - self.detect_step)
                if (self.detect_step is not None and self.verified_step is not None)
                else None
            ),
        }
        return self._obs(), float(reward), done, info
