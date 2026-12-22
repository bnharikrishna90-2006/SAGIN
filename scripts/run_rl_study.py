#!/usr/bin/env python3
"""Multi-seed RAMRL-CMDP study comparing E1, E4, E5a, E5b, E5c, and E6 + figures.

NOTE: Runs in the pure-NumPy synthetic CMDP simulator (NOT NS-3 / Raspberry Pi).
Outputs:
  - outputs/results/rl_study_results.json
  - outputs/results/rl_study_summary.md
  - outputs/results/rl_worked_calculations.json
  - outputs/figures/rl_learning_curves.png
  - outputs/figures/rl_ablation_comparison.png
  - outputs/figures/rl_action_distribution.png
  - outputs/figures/rl_worked_example.png
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cisha_sagin.recovery.env import ACTION_NAMES, RecoveryAction
from cisha_sagin.recovery.ppo import ppo_clipped_objective
from cisha_sagin.recovery.ramrl import (
    MultiAgentSAGINCMDP,
    RAMRLPPOAgent,
    compute_safety_cost,
    compute_step_reward,
    deterministic_multiagent_action,
    gae_td_error,
    lagrangian_dual_update,
)
from cisha_sagin.recovery.safety_shield import SafetyShield


WATERMARK = "SYNTHETIC multi-agent CMDP simulation — NOT measured NS-3 or Raspberry Pi hardware results"


def _evaluate(
    env: MultiAgentSAGINCMDP,
    n_episodes: int,
    agent: Optional[RAMRLPPOAgent] = None,
    mode: str = "e1",
    shield: Optional[SafetyShield] = None,
) -> Dict[str, Any]:
    pdrs, lats, t_recs = [], [], []
    raw_vs, exec_vs, blocks = 0, 0, 0
    false_q, total_q = 0, 0
    action_hist: Dict[str, List[int]] = {
        sc: [0] * len(RecoveryAction) for sc in ("benign", "congestion", "known_attack", "unseen_attack")
    }

    for ep in range(n_episodes):
        obs_list = env.reset()
        done = False
        last_pdr, last_lat = 0.0, 0.0
        while not done:
            if mode == "e1":
                acts = [int(RecoveryAction.NO_OP)] * env.n_agents
            elif mode == "e4":
                acts = [deterministic_multiagent_action(o) for o in obs_list]
            else:
                assert agent is not None
                acts = [agent.select_action(o, deterministic=True)[0] for o in obs_list]

            obs_list, _rews, _costs, done, info = env.step(acts, shield=shield)
            last_pdr = info["pdr_pct"]
            last_lat = info["latency_ms"]
            raw_vs += info["raw_violations"]
            exec_vs += info["exec_violations"]
            blocks += info["shield_blocks"]
            false_q += info["false_quarantines"]
            total_q += info["total_quarantines"]
            for sc, act_id in zip(info["scenarios"], info["executed_actions"]):
                action_hist[sc][act_id] += 1

        pdrs.append(last_pdr)
        lats.append(last_lat)
        t_recs.extend(info["recovery_steps"])

    return {
        "pdr_pct": float(np.mean(pdrs)),
        "latency_ms": float(np.mean(lats)),
        "t_rec_steps": float(np.mean(t_recs)) if t_recs else 0.0,
        "uq_pct": (false_q / total_q) * 100.0 if total_q > 0 else 0.0,
        "raw_violations": float(raw_vs),
        "exec_violations": float(exec_vs),
        "shield_blocks": float(blocks),
        "action_hist": action_hist,
    }


def _agg(rows: List[Dict[str, Any]], key: str) -> Dict[str, float]:
    vals = [r[key] for r in rows]
    return {"mean": round(float(np.mean(vals)), 2), "std": round(float(np.std(vals)), 2)}


def _run_worked_rl_calculations() -> List[Dict[str, Any]]:
    r_heal = compute_step_reward(pdr=0.96, latency_ms=33.0, energy_cost=0.18, heal_event=1.2)
    r_cong = compute_step_reward(pdr=0.90, latency_ms=72.0, energy_cost=0.10, heal_event=0.35)
    c_prem = compute_safety_cost(RecoveryAction.QUARANTINE_NODE, True, 1, 3, True, False, 0.8)
    c_ver = compute_safety_cost(RecoveryAction.QUARANTINE_NODE, True, 3, 3, True, True, 0.8)
    c_ben = compute_safety_cost(RecoveryAction.QUARANTINE_NODE, False, 3, 3, True, True, 0.8)
    delta = gae_td_error(reward=2.494, value_curr=1.20, value_next=1.50, gamma=0.99, done=False)
    l_pos = ppo_clipped_objective(1.3, 2.0, 0.2)
    l_neg = ppo_clipped_objective(1.3, -1.0, 0.2)
    lam1 = lagrangian_dual_update(lam=0.50, mean_cost=0.14, cost_budget=0.02, eta_lambda=0.50)

    items = [
        ("9a. Reward (verified heal step)", r_heal, 4.8940),
        ("9b. Reward (congestion rate-limit)", r_cong, 2.1400),
        ("9c. Cost (premature quarantine)", c_prem, 1.0000),
        ("9d. Cost (verified quarantine)", c_ver, 0.0000),
        ("9e. Cost (benign quarantine)", c_ben, 1.0000),
        ("9f. GAE 1-step TD error delta_t", delta, 2.7790),
        ("9g. PPO clip (r=1.3, A=+2)", l_pos, 2.4000),
        ("9h. PPO clip (r=1.3, A=-1)", l_neg, -1.3000),
        ("9i. Dual update lambda_1", lam1, 0.5600),
    ]
    out = []
    for name, comp, exp in items:
        out.append({"calculation": name, "computed": round(comp, 4), "expected": exp, "passed": abs(comp - exp) <= 1e-3})
    return out


def main() -> int:
    seeds = [42, 43, 44, 45, 46]
    train_eps = 220
    eval_eps = 40

    methods = ["E1", "E4", "E5a", "E5b", "E5c", "E6"]
    labels = {
        "E1": "Conventional Routing (no defense)",
        "E4": "Deterministic Rules + Safety Shield",
        "E5a": "Unconstrained PPO (no Lag, no shield)",
        "E5b": "PPO-Lagrangian (soft cost, no shield)",
        "E5c": "Constrained PPO + Safety Shield",
        "E6": "Full RAMRL CISHA-SAGIN (CTDE + Lag + Shield)",
    }

    per_method_eval: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}
    curves: Dict[str, Dict[str, List[List[float]]]] = {
        m: {"rewards": [], "exec_violations": [], "lambdas": []} for m in ("E5a", "E5b", "E5c", "E6")
    }
    e6_hist_total = {sc: np.zeros(len(RecoveryAction), dtype=float) for sc in ("benign", "congestion", "known_attack", "unseen_attack")}

    for seed in seeds:
        eval_env_fn = lambda: MultiAgentSAGINCMDP(n_agents=4, max_steps=18, persistence_target=3, seed=seed + 1000)

        # E1 & E4
        per_method_eval["E1"].append(_evaluate(eval_env_fn(), eval_eps, mode="e1"))
        per_method_eval["E4"].append(_evaluate(eval_env_fn(), eval_eps, mode="e4", shield=SafetyShield(0.65, 3, 15.0)))

        # E5a: Unconstrained PPO
        a_5a = RAMRLPPOAgent(use_lagrangian=False, seed=seed)
        c_5a = a_5a.train(MultiAgentSAGINCMDP(seed=seed), episodes=train_eps, shield=None)
        per_method_eval["E5a"].append(_evaluate(eval_env_fn(), eval_eps, agent=a_5a, mode="rl", shield=None))
        for k in curves["E5a"]:
            curves["E5a"][k].append(c_5a[k])

        # E5b: PPO-Lagrangian (no shield)
        a_5b = RAMRLPPOAgent(use_lagrangian=True, cost_budget=0.08, lambda_init=0.15, eta_lambda=0.08, lambda_max=1.5, seed=seed)
        c_5b = a_5b.train(MultiAgentSAGINCMDP(seed=seed), episodes=train_eps, shield=None)
        per_method_eval["E5b"].append(_evaluate(eval_env_fn(), eval_eps, agent=a_5b, mode="rl", shield=None))
        for k in curves["E5b"]:
            curves["E5b"][k].append(c_5b[k])

        # E5c: Constrained PPO + Hard Safety Shield (no Lagrangian)
        a_5c = RAMRLPPOAgent(use_lagrangian=False, seed=seed)
        c_5c = a_5c.train(MultiAgentSAGINCMDP(seed=seed), episodes=train_eps, shield=SafetyShield(0.65, 3, 15.0))
        per_method_eval["E5c"].append(_evaluate(eval_env_fn(), eval_eps, agent=a_5c, mode="rl", shield=SafetyShield(0.65, 3, 15.0)))
        for k in curves["E5c"]:
            curves["E5c"][k].append(c_5c[k])

        # E6: Full RAMRL CISHA-SAGIN (CTDE + PPO-Lagrangian + Hard Shield)
        a_6 = RAMRLPPOAgent(use_lagrangian=True, cost_budget=0.08, lambda_init=0.15, eta_lambda=0.08, lambda_max=1.5, seed=seed)
        c_6 = a_6.train(MultiAgentSAGINCMDP(seed=seed, include_detection_noise=True), episodes=train_eps, shield=SafetyShield(0.65, 3, 15.0))
        ev_6 = _evaluate(eval_env_fn(), eval_eps, agent=a_6, mode="rl", shield=SafetyShield(0.65, 3, 15.0))
        per_method_eval["E6"].append(ev_6)
        for sc in e6_hist_total:
            e6_hist_total[sc] += np.asarray(ev_6["action_hist"][sc], dtype=float)
        for k in curves["E6"]:
            curves["E6"][k].append(c_6[k])

    summary: Dict[str, Any] = {}
    for m in methods:
        rows = per_method_eval[m]
        summary[m] = {
            "label": labels[m],
            "pdr_pct": _agg(rows, "pdr_pct"),
            "latency_ms": _agg(rows, "latency_ms"),
            "t_rec_steps": _agg(rows, "t_rec_steps"),
            "uq_pct": _agg(rows, "uq_pct"),
            "raw_violations": _agg(rows, "raw_violations"),
            "exec_violations": _agg(rows, "exec_violations"),
            "shield_blocks": _agg(rows, "shield_blocks"),
        }

    worked = _run_worked_rl_calculations()
    assert all(w["passed"] for w in worked), f"Worked RL calc failed: {worked}"

    res_dir = Path("outputs/results")
    fig_dir = Path("outputs/figures")
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    full_json = {
        "disclaimer": WATERMARK,
        "config": {"seeds": seeds, "n_agents": 4, "train_episodes": train_eps, "eval_episodes_per_seed": eval_eps, "cost_budget_d": 0.02, "clip_epsilon": 0.2},
        "summary": summary,
        "worked_calculations": worked,
        "e6_action_distribution": {sc: e6_hist_total[sc].tolist() for sc in e6_hist_total},
    }
    (res_dir / "rl_study_results.json").write_text(json.dumps(full_json, indent=2), encoding="utf-8")
    (res_dir / "rl_worked_calculations.json").write_text(json.dumps(worked, indent=2), encoding="utf-8")

    # Markdown table
    md = [
        "# Multi-Seed RAMRL-CMDP Ablation Results (Synthetic)",
        "",
        f"> **Disclaimer:** {WATERMARK}. Seeds: `{seeds}` (`{train_eps}` train / `{eval_eps}` eval episodes per seed, 4 cooperative UAV agents).",
        "",
        "| ID | Method | PDR (%) | Latency (ms) | `T_rec` (steps) | `U_q` (%) | Raw Viol. | Exec. Viol. | Shield Blocks |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in methods:
        s = summary[m]
        md.append(
            f"| **{m}** | {s['label']} | "
            f"{s['pdr_pct']['mean']:.1f} ± {s['pdr_pct']['std']:.1f} | "
            f"{s['latency_ms']['mean']:.1f} ± {s['latency_ms']['std']:.1f} | "
            f"{s['t_rec_steps']['mean']:.2f} ± {s['t_rec_steps']['std']:.2f} | "
            f"{s['uq_pct']['mean']:.1f} ± {s['uq_pct']['std']:.1f} | "
            f"{s['raw_violations']['mean']:.1f} | "
            f"**{s['exec_violations']['mean']:.1f}** | "
            f"{s['shield_blocks']['mean']:.1f} |"
        )
    (res_dir / "rl_study_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # --- Figure 1: Multi-seed learning curves (Reward, Executed Violations, Lambda) ---
    def smooth(arr: np.ndarray, w: int = 12) -> np.ndarray:
        kernel = np.ones(w) / w
        return np.convolve(arr, kernel, mode="valid")

    palette = {"E5a": "#ef4444", "E5b": "#f59e0b", "E5c": "#3b82f6", "E6": "#22c55e"}
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
    for m in ("E5a", "E5b", "E5c", "E6"):
        rw = np.asarray(curves[m]["rewards"])
        sm = np.array([smooth(r) for r in rw])
        xs = np.arange(sm.shape[1])
        mu, sd = sm.mean(axis=0), sm.std(axis=0)
        axes[0].plot(xs, mu, color=palette[m], label=m, lw=2)
        axes[0].fill_between(xs, mu - sd, mu + sd, color=palette[m], alpha=0.14)

        ev = np.asarray(curves[m]["exec_violations"])
        sm_v = np.array([smooth(v) for v in ev])
        mu_v, sd_v = sm_v.mean(axis=0), sm_v.std(axis=0)
        axes[1].plot(xs, mu_v, color=palette[m], label=m, lw=2)
        axes[1].fill_between(xs, np.maximum(0, mu_v - sd_v), mu_v + sd_v, color=palette[m], alpha=0.14)

    for m in ("E5b", "E6"):
        lm = np.asarray(curves[m]["lambdas"])
        xs_l = np.arange(lm.shape[1])
        mu_l, sd_l = lm.mean(axis=0), lm.std(axis=0)
        axes[2].plot(xs_l, mu_l, color=palette[m], label=m, lw=2)
        axes[2].fill_between(xs_l, np.maximum(0, mu_l - sd_l), mu_l + sd_l, color=palette[m], alpha=0.16)

    axes[0].set_title("Episode Mean Reward (smoothed)")
    axes[0].set_xlabel("Training Episode")
    axes[0].set_ylabel("Mean Reward")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Executed Safety Violations / Episode")
    axes[1].set_xlabel("Training Episode")
    axes[1].set_ylabel("Violations (Lower Better)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].set_title("Lagrangian Multiplier λ Convergence")
    axes[2].set_xlabel("Training Episode")
    axes[2].set_ylabel("Dual Multiplier λ")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    fig.suptitle(f"RAMRL-CMDP Multi-Seed Learning Curves (5 Seeds)\n{WATERMARK}", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(fig_dir / "rl_learning_curves.png", dpi=160)
    plt.close(fig)

    # --- Figure 2: E1 / E4 / E5a / E5b / E5c / E6 Ablation Comparison ---
    x = np.arange(len(methods))
    colors = ["#94a3b8", "#64748b", "#ef4444", "#f59e0b", "#3b82f6", "#22c55e"]
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
    metrics_cfg = [
        ("pdr_pct", "Mean PDR (%)", "Packet Delivery Ratio (Higher Better)", (0, 108)),
        ("latency_ms", "Mean Latency (ms)", "End-to-End Latency (Lower Better)", None),
        ("exec_violations", "Exec. Safety Violations (40 eps)", "Executed Violations (Lower Better)", None),
    ]
    for ax, (mk, yl, tt, ylim) in zip(axes, metrics_cfg):
        mus = [summary[m][mk]["mean"] for m in methods]
        sds = [summary[m][mk]["std"] for m in methods]
        bars = ax.bar(x, mus, yerr=sds, capsize=3, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(methods)
        ax.set_ylabel(yl)
        ax.set_title(tt)
        top = max(m + s for m, s in zip(mus, sds))
        if ylim:
            ax.set_ylim(*ylim)
        else:
            ax.set_ylim(0, max(5.0, top * 1.18))
        ax.grid(axis="y", alpha=0.3)
        pad = ax.get_ylim()[1] * 0.025
        for b, v, s in zip(bars, mus, sds):
            ax.text(b.get_x() + b.get_width() / 2, v + s + pad, f"{v:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    fig.suptitle(f"CISHA-SAGIN RL Ablation: E1 vs E4 vs E5a–c vs E6 (Mean ± Std, 5 Seeds)\n{WATERMARK}", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(fig_dir / "rl_ablation_comparison.png", dpi=160)
    plt.close(fig)

    # --- Figure 3: Learned E6 Action Distribution Heatmap ---
    sc_names = ["benign", "congestion", "known_attack", "unseen_attack"]
    act_names = [ACTION_NAMES[RecoveryAction(i)].replace("_", "\n") for i in range(len(RecoveryAction))]
    mat = np.zeros((len(sc_names), len(RecoveryAction)))
    for r, sc in enumerate(sc_names):
        tot = float(np.sum(e6_hist_total[sc]))
        mat[r] = (e6_hist_total[sc] / tot * 100.0) if tot > 0 else 0.0

    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(np.arange(len(act_names)))
    ax.set_xticklabels(act_names, fontsize=8.5)
    ax.set_yticks(np.arange(len(sc_names)))
    ax.set_yticklabels(["Benign", "Congestion\n(Non-Attack)", "Known\nAttack", "Unseen\nAttack"], fontsize=9.5)
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            val = mat[r, c]
            ax.text(c, r, f"{val:.1f}%", ha="center", va="center", color="white" if val > 55 else "black", fontsize=8.5, fontweight="bold")
    fig.colorbar(im, ax=ax, label="Share of Executed Actions (%)")
    ax.set_title(f"E6 RAMRL Executed Action Distribution by Scenario\n{WATERMARK}", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "rl_action_distribution.png", dpi=160)
    plt.close(fig)

    # --- Figure 4: Worked PPO Clipped Surrogate + Lagrangian Visualization ---
    rs = np.linspace(0.5, 1.6, 250)
    eps = 0.2
    y_pos = [ppo_clipped_objective(float(r), 2.0, eps) for r in rs]
    y_neg = [ppo_clipped_objective(float(r), -1.0, eps) for r in rs]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.8))
    axes[0].plot(rs, y_pos, lw=2.2, color="#2563eb", label="L_CLIP (A_t = +2.0)")
    axes[0].axvline(1.0 - eps, ls="--", color="gray", lw=1)
    axes[0].axvline(1.0 + eps, ls="--", color="gray", lw=1)
    axes[0].scatter([1.3], [2.4], color="#dc2626", s=60, zorder=5, label="Worked pt: (1.3, 2.4)")
    axes[0].set_title("PPO Clipped Surrogate (Positive Advantage)")
    axes[0].set_xlabel("Probability Ratio r_t")
    axes[0].set_ylabel("Objective Value")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(rs, y_neg, lw=2.2, color="#16a34a", label="L_CLIP (A_t = -1.0)")
    axes[1].axvline(1.0 - eps, ls="--", color="gray", lw=1)
    axes[1].axvline(1.0 + eps, ls="--", color="gray", lw=1)
    axes[1].scatter([1.3], [-1.3], color="#dc2626", s=60, zorder=5, label="Worked pt: (1.3, -1.3)")
    axes[1].set_title("PPO Clipped Surrogate (Negative Advantage)")
    axes[1].set_xlabel("Probability Ratio r_t")
    axes[1].set_ylabel("Objective Value")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.suptitle(f"Section V-G Worked RL Verification: PPO Clipping (eps = 0.2)\n{WATERMARK}", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(fig_dir / "rl_worked_example.png", dpi=160)
    plt.close(fig)

    print("\n".join(md))
    print("\nWorked RL Calculations:", sum(1 for w in worked if w["passed"]), "/", len(worked), "passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
