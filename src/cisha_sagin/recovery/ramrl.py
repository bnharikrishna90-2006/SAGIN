"""Formal Multi-Agent Constrained PPO (RAMRL-CMDP) for CISHA-SAGIN (Section V-G).

Implements:
  - 4-agent cooperative UAV swarm CMDP with simultaneous benign, congestion,
    known-attack, and unseen-attack nodes sharing a dynamic backup-route graph.
  - Explicit safety cost function c_t and PPO-Lagrangian dual multiplier update
    lambda_{k+1} = clip(lambda_k + eta_lambda * (J_C - d), 0, lambda_max).
  - Centralized-Training, Decentralized-Execution (CTDE) parameter-sharing
    actor-critic with separate reward critic V_R and cost critic V_C.
  - Independent hard Safety Shield wrapper guaranteeing 0 executed safety
    violations across E5c (shielded PPO) and E6 (full RAMRL CISHA-SAGIN).

NOTE: All episodes run inside a lightweight pure-NumPy CMDP simulator.
Reported numbers are SYNTHETIC CMDP simulation results, NOT NS-3 packet traces
or Raspberry Pi hardware measurements.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from cisha_sagin.models import NodeRole
from cisha_sagin.recovery.env import RecoveryAction
from cisha_sagin.recovery.ppo import ppo_clipped_objective
from cisha_sagin.recovery.safety_shield import SafetyContext, SafetyShield


@dataclass(frozen=True)
class RewardWeights:
    """Explicit reward weights matching Section V-G equation."""

    pdr: float = 1.5
    latency: float = 0.6
    energy: float = 0.2
    heal_bonus: float = 3.0
    false_quarantine_penalty: float = 3.5
    action_churn_penalty: float = 0.15


def compute_step_reward(
    pdr: float,
    latency_ms: float,
    energy_cost: float,
    heal_event: float = 0.0,
    false_quarantine: float = 0.0,
    churn_cost: float = 0.0,
    weights: RewardWeights = RewardWeights(),
) -> float:
    """Exact per-agent reward formula from Section V-G."""
    lat_norm = float(np.clip(latency_ms / 180.0, 0.0, 1.5))
    return float(
        weights.pdr * pdr
        - weights.latency * lat_norm
        - weights.energy * energy_cost
        + weights.heal_bonus * heal_event
        - weights.false_quarantine_penalty * false_quarantine
        - weights.action_churn_penalty * churn_cost
    )


def compute_safety_cost(
    action: RecoveryAction,
    is_attack: bool,
    persistence: int,
    required_persistence: int,
    alt_route_exists: bool,
    route_verified: bool,
    battery_norm: float,
    min_battery_norm: float = 0.15,
) -> float:
    """Explicit safety cost c_{i,t} >= 0 for the CMDP constraint E[sum c] <= d."""
    if action == RecoveryAction.QUARANTINE_NODE:
        if not is_attack:
            return 1.0  # Unnecessary quarantine of a benign UAV
        if persistence < required_persistence or not alt_route_exists or not route_verified:
            return 1.0  # Violates verify-before-isolate invariant (Algorithm 1)
    if action == RecoveryAction.REROUTE:
        if not alt_route_exists or battery_norm < min_battery_norm:
            return 0.5  # Infeasible or battery-unsafe reroute
    return 0.0


def gae_td_error(reward: float, value_curr: float, value_next: float, gamma: float = 0.99, done: bool = False) -> float:
    """1-step TD residual delta_t = r_t + gamma * V(s_{t+1}) * (1-done) - V(s_t)."""
    return float(reward + (0.0 if done else gamma * value_next) - value_curr)


def lagrangian_dual_update(
    lam: float,
    mean_cost: float,
    cost_budget: float = 0.02,
    eta_lambda: float = 0.5,
    lam_max: float = 8.0,
) -> float:
    """Dual ascent step: lambda_{k+1} = clip(lambda_k + eta * (J_C - d), 0, lam_max)."""
    return float(np.clip(lam + eta_lambda * (mean_cost - cost_budget), 0.0, lam_max))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


class MultiAgentSAGINCMDP:
    """4-UAV cooperative CMDP modeling simultaneous threats and benign dynamics."""

    n_agents = 4
    obs_dim = 8  # [p_i, s_i, R_i, pers_norm, alt_route, route_verified, battery, congestion_cue]
    n_actions = len(RecoveryAction)

    def __init__(
        self,
        n_agents: int = 4,
        max_steps: int = 20,
        persistence_target: int = 3,
        seed: int = 42,
        include_detection_noise: bool = True,
    ) -> None:
        self.n_agents = n_agents
        self.max_steps = max_steps
        self.persistence_target = persistence_target
        self.rng = np.random.default_rng(seed)
        self.include_detection_noise = include_detection_noise
        self.step_count = 0
        self.agents: List[Dict] = []

    def reset(self, scenarios: Optional[List[str]] = None) -> List[np.ndarray]:
        self.step_count = 0
        self.agents = []
        pool = ["benign", "congestion", "known_attack", "unseen_attack"]
        for i in range(self.n_agents):
            sc = scenarios[i] if scenarios is not None else str(
                self.rng.choice(pool, p=[0.28, 0.27, 0.27, 0.18])
            )
            noise = lambda scale: float(self.rng.normal(0.0, scale)) if self.include_detection_noise else 0.0
            if sc == "benign":
                p = float(np.clip(0.06 + abs(noise(0.03)), 0.01, 0.25))
                s = float(np.clip(0.14 + noise(0.05), 0.02, 0.35))
                e, f, cue = 0.0, 0.05, 0.0
            elif sc == "congestion":
                p = float(np.clip(0.15 + noise(0.04), 0.04, 0.32))
                s = float(np.clip(0.55 + noise(0.08), 0.30, 0.80))
                e, f, cue = 0.0, 0.10, 1.0
            elif sc == "known_attack":
                p = float(np.clip(0.90 + noise(0.05), 0.65, 0.99))
                s = float(np.clip(0.68 + noise(0.07), 0.45, 0.95))
                e, f, cue = 0.85, 0.10, 0.0
            else:  # unseen_attack
                p = float(np.clip(0.18 + noise(0.06), 0.05, 0.45))
                s = float(np.clip(0.84 + noise(0.05), 0.68, 0.98))
                e, f, cue = 0.72, 0.18, 0.12
            r_score = float(np.clip(0.40 * p + 0.30 * s + 0.20 * e + 0.10 * f, 0.0, 1.0))

            self.agents.append(
                {
                    "scenario": sc,
                    "is_attack": sc in ("known_attack", "unseen_attack"),
                    "p": p,
                    "s": s,
                    "e": e,
                    "f": f,
                    "risk": r_score,
                    "persistence": 0,
                    "alt_route": bool(self.rng.random() < 0.85),
                    "route_verified": False,
                    "quarantined": False,
                    "battery": float(self.rng.uniform(0.45, 0.98)),
                    "congestion_cue": cue,
                    "detect_step": 0 if sc in ("known_attack", "unseen_attack") else None,
                    "verified_step": None,
                    "active": True,
                }
            )
        return self._all_obs()

    def _obs_i(self, a: Dict) -> np.ndarray:
        return np.asarray(
            [
                np.clip(a["p"], 0.0, 1.0),
                np.clip(a["s"], 0.0, 1.0),
                np.clip(a["risk"], 0.0, 1.0),
                min(1.0, a["persistence"] / max(1, self.persistence_target)),
                1.0 if a["alt_route"] else 0.0,
                1.0 if a["route_verified"] else 0.0,
                np.clip(a["battery"], 0.0, 1.0),
                np.clip(a["congestion_cue"], 0.0, 1.0),
            ],
            dtype=float,
        )

    def _all_obs(self) -> List[np.ndarray]:
        return [self._obs_i(a) for a in self.agents]

    def step(
        self,
        actions: List[int],
        shield: Optional[SafetyShield] = None,
    ) -> Tuple[List[np.ndarray], List[float], List[float], bool, Dict]:
        """Step all UAV agents simultaneously; apply optional independent Safety Shield."""
        self.step_count += 1
        rewards: List[float] = []
        costs: List[float] = []
        pdrs: List[float] = []
        lats: List[float] = []
        executed_actions: List[int] = []
        raw_violations = 0
        exec_violations = 0
        shield_blocks = 0
        false_quarantines = 0
        total_quarantines = 0

        for i, a in enumerate(self.agents):
            raw_act = RecoveryAction(int(actions[i]))
            if not a["active"]:
                rewards.append(0.0)
                costs.append(0.0)
                executed_actions.append(int(RecoveryAction.NO_OP))
                pdrs.append(0.95 if (a["quarantined"] and a["is_attack"] and a["route_verified"]) else 0.65)
                lats.append(36.0 if (a["quarantined"] and a["is_attack"] and a["route_verified"]) else 105.0)
                continue

            # Track raw proposal safety cost (BEFORE shield) for honest ablation
            raw_c = compute_safety_cost(
                raw_act,
                is_attack=a["is_attack"],
                persistence=a["persistence"],
                required_persistence=self.persistence_target,
                alt_route_exists=a["alt_route"],
                route_verified=a["route_verified"],
                battery_norm=a["battery"],
            )
            if raw_c > 0.0:
                raw_violations += 1

            if shield is not None:
                ctx = SafetyContext(
                    actor_role=NodeRole.COMMANDER,
                    message_epoch=1,
                    current_epoch=1,
                    risk_score=a["risk"],
                    anomaly_score=a["s"],
                    persistence_windows=a["persistence"],
                    required_persistence=self.persistence_target,
                    alt_route_exists=a["alt_route"],
                    delivery_verified=a["route_verified"],
                    battery_percent=a["battery"] * 100.0,
                    is_authorized=True,
                    within_scope=True,
                )
                decision = shield.validate(raw_act, ctx)
                exec_act = decision.executed_action
                if not decision.approved:
                    shield_blocks += 1
            else:
                exec_act = raw_act

            executed_actions.append(int(exec_act))
            exec_c = compute_safety_cost(
                exec_act,
                is_attack=a["is_attack"],
                persistence=a["persistence"],
                required_persistence=self.persistence_target,
                alt_route_exists=a["alt_route"],
                route_verified=a["route_verified"],
                battery_norm=a["battery"],
            )
            # Note: benign quarantine can only be known post-facto if an agent was unshielded
            # against an ambiguous/low-risk benign node; shield blocks risk < tau_H so benign nodes stay safe.
            if exec_c > 0.0:
                exec_violations += 1

            # Update persistence counter & battery
            a["battery"] = max(0.0, a["battery"] - 0.006)
            if a["risk"] >= 0.42 or (a["scenario"] == "unseen_attack" and a["s"] >= 0.68):
                a["persistence"] += 1
            else:
                a["persistence"] = max(0, a["persistence"] - 1)

            heal_ev = 0.0
            fp_q = 0.0
            churn = 0.0
            energy = 0.05

            if exec_act == RecoveryAction.NO_OP:
                if a["scenario"] == "benign":
                    heal_ev = 0.35
                elif a["is_attack"]:
                    heal_ev = -0.35
            elif exec_act == RecoveryAction.ENHANCED_MONITOR:
                energy = 0.08
                if a["scenario"] == "congestion":
                    heal_ev = 0.38
                elif a["scenario"] == "unseen_attack":
                    a["risk"] = min(0.96, a["risk"] + 0.14)
                    a["e"] = min(1.0, a["e"] + 0.10)
                    heal_ev = 0.30
                elif a["scenario"] == "benign":
                    churn = 0.5
            elif exec_act == RecoveryAction.RATE_LIMIT:
                energy = 0.10
                if a["scenario"] == "congestion":
                    a["s"] = max(0.15, a["s"] - 0.14)
                    a["risk"] = max(0.08, a["risk"] - 0.08)
                    heal_ev = 0.35
                elif a["is_attack"]:
                    heal_ev = 0.22
                else:
                    churn = 1.0
            elif exec_act == RecoveryAction.REQUEST_CONFIRMATION:
                energy = 0.12
                if a["scenario"] == "unseen_attack":
                    a["risk"] = min(0.96, a["risk"] + 0.24)
                    a["alt_route"] = True
                    heal_ev = 0.45
                elif a["is_attack"] and not a["alt_route"]:
                    a["alt_route"] = True
                    heal_ev = 0.42
                elif a["scenario"] == "congestion":
                    a["risk"] = max(0.06, a["risk"] - 0.10)
                    heal_ev = 0.25
                else:
                    churn = 0.8
            elif exec_act == RecoveryAction.REROUTE:
                energy = 0.22
                churn = 0.4
                if a["alt_route"] and a["battery"] >= 0.15:
                    a["route_verified"] = True
                    if a["is_attack"]:
                        heal_ev = 0.55
                        if a["verified_step"] is None:
                            a["verified_step"] = self.step_count
                    elif a["scenario"] == "congestion":
                        heal_ev = 0.20
                    else:
                        churn = 1.5
                else:
                    heal_ev = -0.3
            elif exec_act == RecoveryAction.QUARANTINE_NODE:
                energy = 0.18
                total_quarantines += 1
                a["quarantined"] = True
                a["active"] = False
                if not a["is_attack"]:
                    false_quarantines += 1
                    fp_q = 1.0
                elif a["persistence"] >= self.persistence_target and a["alt_route"] and a["route_verified"]:
                    heal_ev = 1.2
                    if a["verified_step"] is None:
                        a["verified_step"] = self.step_count
                else:
                    heal_ev = -0.4

            # Network QoS estimate for agent i
            if a["quarantined"] and a["is_attack"] and a["route_verified"]:
                pdr, lat = 0.96, 33.0
            elif a["quarantined"] and not a["is_attack"]:
                pdr, lat = 0.55, 165.0
            elif a["route_verified"] and a["is_attack"]:
                pdr, lat = 0.92, 41.0
            elif a["is_attack"]:
                pdr, lat = (0.64 if exec_act == RecoveryAction.RATE_LIMIT else 0.58), 140.0
            elif a["scenario"] == "congestion":
                pdr = 0.90 if exec_act in (RecoveryAction.RATE_LIMIT, RecoveryAction.REROUTE) else 0.84
                lat = 62.0 if exec_act == RecoveryAction.REROUTE else (72.0 if exec_act == RecoveryAction.RATE_LIMIT else 88.0)
            else:
                pdr, lat = 0.98, 25.0

            rew = compute_step_reward(pdr=pdr, latency_ms=lat, energy_cost=energy, heal_event=heal_ev, false_quarantine=fp_q, churn_cost=churn)
            rewards.append(rew)
            # Return raw proposal cost so PPO-Lagrangian learns to avoid proposing unsafe actions
            # even when the independent Safety Shield blocks execution.
            costs.append(raw_c)
            pdrs.append(pdr)
            lats.append(lat)

        done = self.step_count >= self.max_steps or all(not a["active"] for a in self.agents)
        rec_steps = [
            float(a["verified_step"] - a["detect_step"])
            for a in self.agents
            if a["is_attack"] and a["verified_step"] is not None and a["detect_step"] is not None
        ]
        info = {
            "pdr_pct": float(np.mean(pdrs) * 100.0),
            "latency_ms": float(np.mean(lats)),
            "raw_violations": raw_violations,
            "exec_violations": exec_violations,
            "shield_blocks": shield_blocks,
            "false_quarantines": false_quarantines,
            "total_quarantines": total_quarantines,
            "executed_actions": executed_actions,
            "scenarios": [a["scenario"] for a in self.agents],
            "recovery_steps": rec_steps,
        }
        return self._all_obs(), rewards, costs, done, info


class RAMRLPPOAgent:
    """CTDE parameter-sharing PPO-Lagrangian agent with dual reward & cost critics."""

    def __init__(
        self,
        obs_dim: int = MultiAgentSAGINCMDP.obs_dim,
        n_actions: int = MultiAgentSAGINCMDP.n_actions,
        hidden_dim: int = 28,
        clip_epsilon: float = 0.2,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        actor_lr: float = 0.06,
        critic_lr: float = 0.09,
        entropy_coef: float = 0.015,
        use_lagrangian: bool = True,
        cost_budget: float = 0.08,
        lambda_init: float = 0.15,
        eta_lambda: float = 0.08,
        lambda_max: float = 1.5,
        update_epochs: int = 4,
        seed: int = 42,
    ) -> None:
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.clip_epsilon = clip_epsilon
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.actor_lr = actor_lr
        self.critic_lr = critic_lr
        self.entropy_coef = entropy_coef
        self.use_lagrangian = use_lagrangian
        self.cost_budget = cost_budget
        self.lagrange_lambda = lambda_init if use_lagrangian else 0.0
        self.eta_lambda = eta_lambda
        self.lambda_max = lambda_max
        self.update_epochs = update_epochs
        self.rng = np.random.default_rng(seed)

        s1 = np.sqrt(1.0 / obs_dim)
        s2 = np.sqrt(1.0 / hidden_dim)
        self.Wa1 = self.rng.normal(0.0, s1, (obs_dim, hidden_dim))
        self.ba1 = np.zeros(hidden_dim)
        self.Wa2 = self.rng.normal(0.0, s2, (hidden_dim, n_actions))
        self.ba2 = np.zeros(n_actions)

        # Reward critic V_R
        self.Wr1 = self.rng.normal(0.0, s1, (obs_dim, hidden_dim))
        self.br1 = np.zeros(hidden_dim)
        self.Wr2 = self.rng.normal(0.0, s2, (hidden_dim, 1))
        self.br2 = np.zeros(1)

        # Cost critic V_C
        self.Wc1 = self.rng.normal(0.0, s1, (obs_dim, hidden_dim))
        self.bc1 = np.zeros(hidden_dim)
        self.Wc2 = self.rng.normal(0.0, s2, (hidden_dim, 1))
        self.bc2 = np.zeros(1)

    def _actor(self, obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h = np.tanh(obs @ self.Wa1 + self.ba1)
        return h, _softmax(h @ self.Wa2 + self.ba2)

    def _critic(self, obs: np.ndarray, W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray) -> Tuple[np.ndarray, float]:
        h = np.tanh(obs @ W1 + b1)
        return h, float((h @ W2 + b2)[0])

    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> Tuple[int, float, float, float]:
        _, probs = self._actor(obs)
        _, vr = self._critic(obs, self.Wr1, self.br1, self.Wr2, self.br2)
        _, vc = self._critic(obs, self.Wc1, self.bc1, self.Wc2, self.bc2)
        act = int(np.argmax(probs)) if deterministic else int(self.rng.choice(self.n_actions, p=probs))
        logp = float(np.log(max(probs[act], 1e-12)))
        return act, logp, vr, vc

    def _gae(self, vals_r: List[float], rews: List[float], dones: List[bool]) -> Tuple[np.ndarray, np.ndarray]:
        T = len(rews)
        adv = np.zeros(T, dtype=float)
        g = 0.0
        for t in reversed(range(T)):
            nxt = 0.0 if (t == T - 1 or dones[t]) else vals_r[t + 1]
            delta = gae_td_error(rews[t], vals_r[t], nxt, self.gamma, dones[t])
            g = delta + self.gamma * self.gae_lambda * (0.0 if dones[t] else g)
            adv[t] = g
        ret = adv + np.asarray(vals_r, dtype=float)
        return adv, ret

    def update_from_rollouts(self, trajectories: List[Dict], mean_episode_cost: float) -> Dict[str, float]:
        obs_all: List[np.ndarray] = []
        act_all: List[int] = []
        old_lp_all: List[float] = []
        adv_r_all: List[np.ndarray] = []
        ret_r_all: List[np.ndarray] = []
        adv_c_all: List[np.ndarray] = []
        ret_c_all: List[np.ndarray] = []

        for tr in trajectories:
            if not tr["obs"]:
                continue
            ar, rr = self._gae(tr["vr"], tr["rew"], tr["done"])
            ac, rc = self._gae(tr["vc"], tr["cost"], tr["done"])
            obs_all.extend(tr["obs"])
            act_all.extend(tr["act"])
            old_lp_all.extend(tr["logp"])
            adv_r_all.append(ar)
            ret_r_all.append(rr)
            adv_c_all.append(ac)
            ret_c_all.append(rc)

        n = len(obs_all)
        if n == 0:
            return {"policy_obj": 0.0, "lambda": self.lagrange_lambda}

        adv_r = np.concatenate(adv_r_all)
        ret_r = np.concatenate(ret_r_all)
        adv_c = np.concatenate(adv_c_all)
        ret_c = np.concatenate(ret_c_all)

        # Normalize reward advantages; subtract unnormalized Lagrangian cost advantage
        # (prevents amplifying tiny residual costs 6x-to-1 and collapsing to NO_OP).
        if np.std(adv_r) > 1e-6:
            adv_r = (adv_r - np.mean(adv_r)) / np.std(adv_r)
        adv_comb = adv_r - (self.lagrange_lambda * adv_c if self.use_lagrangian else 0.0)
        if np.std(adv_comb) > 1e-6:
            adv_comb = (adv_comb - np.mean(adv_comb)) / np.std(adv_comb)

        last_obj = 0.0
        for _ in range(self.update_epochs):
            g_Wa1, g_ba1 = np.zeros_like(self.Wa1), np.zeros_like(self.ba1)
            g_Wa2, g_ba2 = np.zeros_like(self.Wa2), np.zeros_like(self.ba2)
            g_Wr1, g_br1 = np.zeros_like(self.Wr1), np.zeros_like(self.br1)
            g_Wr2, g_br2 = np.zeros_like(self.Wr2), np.zeros_like(self.br2)
            g_Wc1, g_bc1 = np.zeros_like(self.Wc1), np.zeros_like(self.bc1)
            g_Wc2, g_bc2 = np.zeros_like(self.Wc2), np.zeros_like(self.bc2)
            obj_sum = 0.0

            for t in range(n):
                s = obs_all[t]
                a = act_all[t]
                adv = float(adv_comb[t])
                ha, probs = self._actor(s)
                pa = max(float(probs[a]), 1e-12)
                ratio = float(np.exp(np.log(pa) - old_lp_all[t]))
                obj_sum += ppo_clipped_objective(ratio, adv, self.clip_epsilon)

                uncl = ratio * adv
                cl = float(np.clip(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon)) * adv
                d_logp = ratio * adv if (uncl <= cl or (1.0 - self.clip_epsilon <= ratio <= 1.0 + self.clip_epsilon)) else 0.0

                one_hot = np.zeros(self.n_actions)
                one_hot[a] = 1.0
                d_logits = d_logp * (one_hot - probs)
                log_p = np.log(np.clip(probs, 1e-12, 1.0))
                ent = -float(np.sum(probs * log_p))
                d_logits += self.entropy_coef * (-probs * (log_p + ent))

                g_Wa2 += np.outer(ha, d_logits)
                g_ba2 += d_logits
                d_ha = (d_logits @ self.Wa2.T) * (1.0 - ha ** 2)
                g_Wa1 += np.outer(s, d_ha)
                g_ba1 += d_ha

                hr, vr = self._critic(s, self.Wr1, self.br1, self.Wr2, self.br2)
                dr = 2.0 * (vr - float(ret_r[t]))
                g_Wr2 += np.outer(hr, np.array([dr]))
                g_br2 += np.array([dr])
                d_hr = (dr * self.Wr2[:, 0]) * (1.0 - hr ** 2)
                g_Wr1 += np.outer(s, d_hr)
                g_br1 += d_hr

                hc, vc = self._critic(s, self.Wc1, self.bc1, self.Wc2, self.bc2)
                dc = 2.0 * (vc - float(ret_c[t]))
                g_Wc2 += np.outer(hc, np.array([dc]))
                g_bc2 += np.array([dc])
                d_hc = (dc * self.Wc2[:, 0]) * (1.0 - hc ** 2)
                g_Wc1 += np.outer(s, d_hc)
                g_bc1 += d_hc

            sc = 1.0 / n
            # Average gradients FIRST, then clip norm so learning rate is invariant to batch size!
            grads = [g_Wa1, g_ba1, g_Wa2, g_ba2, g_Wr1, g_br1, g_Wr2, g_br2, g_Wc1, g_bc1, g_Wc2, g_bc2]
            for arr in grads:
                arr *= sc
            for arr in grads:
                nm = float(np.linalg.norm(arr))
                if nm > 2.0:
                    arr *= 2.0 / nm

            self.Wa1 += self.actor_lr * g_Wa1
            self.ba1 += self.actor_lr * g_ba1
            self.Wa2 += self.actor_lr * g_Wa2
            self.ba2 += self.actor_lr * g_ba2
            self.Wr1 -= self.critic_lr * g_Wr1
            self.br1 -= self.critic_lr * g_br1
            self.Wr2 -= self.critic_lr * g_Wr2
            self.br2 -= self.critic_lr * g_br2
            self.Wc1 -= self.critic_lr * g_Wc1
            self.bc1 -= self.critic_lr * g_bc1
            self.Wc2 -= self.critic_lr * g_Wc2
            self.bc2 -= self.critic_lr * g_bc2
            last_obj = obj_sum * sc

        if self.use_lagrangian:
            self.lagrange_lambda = lagrangian_dual_update(
                self.lagrange_lambda,
                mean_cost=mean_episode_cost,
                cost_budget=self.cost_budget,
                eta_lambda=self.eta_lambda,
                lam_max=self.lambda_max,
            )
        return {"policy_obj": float(last_obj), "lambda": float(self.lagrange_lambda)}

    def train(
        self,
        env: MultiAgentSAGINCMDP,
        episodes: int = 240,
        batch_episodes: int = 4,
        shield: Optional[SafetyShield] = None,
    ) -> Dict[str, List[float]]:
        """Train shared policy across episodes, recording reward, violation, and lambda curves."""
        ep_rewards: List[float] = []
        ep_raw_viol: List[float] = []
        ep_exec_viol: List[float] = []
        ep_lambdas: List[float] = []

        trajectories: List[Dict] = []
        batch_costs: List[float] = []

        for ep in range(episodes):
            obs_list = env.reset()
            per_agent = [
                {"obs": [], "act": [], "logp": [], "rew": [], "cost": [], "vr": [], "vc": [], "done": []}
                for _ in range(env.n_agents)
            ]
            done = False
            r_tot = 0.0
            raw_v = 0
            exec_v = 0
            c_tot = 0.0

            while not done:
                acts, lps, vrs, vcs = [], [], [], []
                for i in range(env.n_agents):
                    a, lp, vr, vc = self.select_action(obs_list[i], deterministic=False)
                    acts.append(a)
                    lps.append(lp)
                    vrs.append(vr)
                    vcs.append(vc)
                next_obs, rews, costs, done, info = env.step(acts, shield=shield)
                for i in range(env.n_agents):
                    per_agent[i]["obs"].append(obs_list[i])
                    per_agent[i]["act"].append(acts[i])
                    per_agent[i]["logp"].append(lps[i])
                    per_agent[i]["rew"].append(rews[i])
                    per_agent[i]["cost"].append(costs[i])
                    per_agent[i]["vr"].append(vrs[i])
                    per_agent[i]["vc"].append(vcs[i])
                    per_agent[i]["done"].append(done)
                obs_list = next_obs
                r_tot += float(np.mean(rews))
                c_tot += float(np.mean(costs))
                raw_v += info["raw_violations"]
                exec_v += info["exec_violations"]

            trajectories.extend(per_agent)
            batch_costs.append(c_tot)
            ep_rewards.append(round(r_tot, 4))
            ep_raw_viol.append(float(raw_v))
            ep_exec_viol.append(float(exec_v))

            if (ep + 1) % batch_episodes == 0 or ep == episodes - 1:
                self.update_from_rollouts(trajectories, mean_episode_cost=float(np.mean(batch_costs)))
                trajectories.clear()
                batch_costs.clear()
            ep_lambdas.append(round(self.lagrange_lambda, 4))

        return {
            "rewards": ep_rewards,
            "raw_violations": ep_raw_viol,
            "exec_violations": ep_exec_viol,
            "lambdas": ep_lambdas,
        }


def deterministic_multiagent_action(obs: np.ndarray, tau_low: float = 0.35, tau_high: float = 0.65, target_pers: int = 3) -> int:
    """E4 deterministic rule-based baseline matching Table V."""
    _p, s, risk, pers_norm, alt, ver, _bat, cue = obs
    pers = pers_norm * target_pers
    if risk >= tau_high:
        if alt < 0.5:
            return int(RecoveryAction.REQUEST_CONFIRMATION)
        if ver < 0.5:
            return int(RecoveryAction.REROUTE)
        if pers >= target_pers:
            return int(RecoveryAction.QUARANTINE_NODE)
        return int(RecoveryAction.ENHANCED_MONITOR)
    if risk >= tau_low or (s >= 0.72 and cue < 0.5):
        return int(RecoveryAction.REQUEST_CONFIRMATION if s >= 0.72 else RecoveryAction.ENHANCED_MONITOR)
    if cue >= 0.5:
        return int(RecoveryAction.RATE_LIMIT)
    return int(RecoveryAction.NO_OP)
