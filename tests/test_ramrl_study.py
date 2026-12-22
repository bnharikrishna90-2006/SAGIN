"""Unit tests for the multi-agent RAMRL-CMDP PPO-Lagrangian implementation."""

from __future__ import annotations

from cisha_sagin.recovery.env import RecoveryAction
from cisha_sagin.recovery.ramrl import (
    MultiAgentSAGINCMDP,
    RAMRLPPOAgent,
    compute_safety_cost,
    compute_step_reward,
    gae_td_error,
    lagrangian_dual_update,
)
from cisha_sagin.recovery.safety_shield import SafetyShield


def test_ramrl_reward_cost_gae_and_dual_math() -> None:
    assert abs(compute_step_reward(0.96, 33.0, 0.18, heal_event=1.2) - 4.894) < 1e-3
    assert compute_safety_cost(RecoveryAction.QUARANTINE_NODE, True, 1, 3, True, False, 0.8) == 1.0
    assert compute_safety_cost(RecoveryAction.QUARANTINE_NODE, True, 3, 3, True, True, 0.8) == 0.0
    assert compute_safety_cost(RecoveryAction.QUARANTINE_NODE, False, 3, 3, True, True, 0.8) == 1.0
    assert abs(gae_td_error(2.494, 1.20, 1.50, 0.99, False) - 2.779) < 1e-3
    assert abs(lagrangian_dual_update(0.50, 0.14, 0.02, 0.50) - 0.56) < 1e-6
    assert lagrangian_dual_update(0.10, 0.0, 0.02, 10.0) == 0.0


def test_safety_shield_guarantees_zero_executed_violations() -> None:
    env = MultiAgentSAGINCMDP(n_agents=4, max_steps=10, persistence_target=3, seed=7)
    shield = SafetyShield(risk_threshold=0.65, required_persistence=3, min_battery_percent=15.0)
    env.reset()
    total_exec_v = 0
    for _ in range(10):
        # Deliberately propose unsafe QUARANTINE on every node every step!
        _, _, _, done, info = env.step([int(RecoveryAction.QUARANTINE_NODE)] * 4, shield=shield)
        total_exec_v += info["exec_violations"]
        if done:
            break
    assert total_exec_v == 0


def test_ramrl_multiagent_training_smoke() -> None:
    env = MultiAgentSAGINCMDP(n_agents=4, max_steps=10, seed=3)
    agent = RAMRLPPOAgent(hidden_dim=12, use_lagrangian=True, seed=3)
    hist = agent.train(env, episodes=8, batch_episodes=4, shield=SafetyShield(0.65, 3, 15.0))
    assert len(hist["rewards"]) == 8
    assert sum(hist["exec_violations"]) == 0.0
