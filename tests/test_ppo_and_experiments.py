"""Smoke tests for PPO agent, E1-E6 runner, and Raspberry Pi edge agent."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from cisha_sagin.evaluation.experiments import run_e1_to_e6
from cisha_sagin.recovery.env import SAGINRecoveryEnv
from cisha_sagin.recovery.ppo import ConstrainedPPOAgent, ppo_clipped_objective


def test_ppo_clipped_and_training_smoke() -> None:
    assert abs(ppo_clipped_objective(1.3, 2.0, 0.2) - 2.4) < 1e-6
    assert abs(ppo_clipped_objective(1.3, -1.0, 0.2) - (-1.3)) < 1e-6
    env = SAGINRecoveryEnv(max_steps=12, seed=5)
    agent = ConstrainedPPOAgent(hidden_dim=12, seed=5)
    rewards = agent.train(env, episodes=10)
    assert len(rewards) == 10


def test_e1_to_e6_pipeline_smoke(tmp_path: Path) -> None:
    res = run_e1_to_e6(output_dir=tmp_path)
    assert set(res["configurations"].keys()) == {"E1", "E2", "E3", "E4", "E5", "E6"}
    assert (tmp_path / "results" / "e1_e6_synthetic_results.json").exists()
    assert (tmp_path / "results" / "e1_e6_synthetic_summary.md").exists()


def test_raspberry_pi_edge_agent_dry_run() -> None:
    edge_path = Path(__file__).resolve().parents[1] / "edge" / "raspberry_pi" / "edge_node.py"
    spec = importlib.util.spec_from_file_location("edge_node", edge_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules["edge_node"] = mod
    spec.loader.exec_module(mod)
    agent = mod.EdgeNodeAgent(node_id="pi-test-1")
    msg, sample = agent.process_window(prob_attack=0.9, anomaly_score=0.7, security_evidence=0.8, staleness_risk=0.1)
    assert msg.auth_tag and sample.authenticated and sample.inference_latency_ms >= 0.0
