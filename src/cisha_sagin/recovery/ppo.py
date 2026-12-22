"""Constrained PPO agent in pure NumPy (Section VI-E calculation 9).

Implements the exact clipped surrogate objective:
    L^CLIP = min(r_t * A_t, clip(r_t, 1 - eps, 1 + eps) * A_t)
with actor-critic policy gradient, GAE advantage estimation, and optional safety
shield wrapping so unsafe proposals are blocked before environment execution.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from cisha_sagin.recovery.env import RecoveryAction, SAGINRecoveryEnv


def ppo_clipped_objective(ratio: float, advantage: float, epsilon: float = 0.2) -> float:
    """Exact PPO clipped surrogate objective from Section VI-E (calculation 9)."""
    clipped = float(np.clip(ratio, 1.0 - epsilon, 1.0 + epsilon))
    return float(min(ratio * advantage, clipped * advantage))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


class ConstrainedPPOAgent:
    """Lightweight reproducible Actor-Critic PPO agent for discrete recovery actions."""

    def __init__(
        self,
        obs_dim: int = SAGINRecoveryEnv.obs_dim,
        n_actions: int = SAGINRecoveryEnv.n_actions,
        hidden_dim: int = 24,
        clip_epsilon: float = 0.2,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        actor_lr: float = 0.015,
        critic_lr: float = 0.03,
        entropy_coef: float = 0.01,
        update_epochs: int = 4,
        seed: int = 42,
    ) -> None:
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim
        self.clip_epsilon = clip_epsilon
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.actor_lr = actor_lr
        self.critic_lr = critic_lr
        self.entropy_coef = entropy_coef
        self.update_epochs = update_epochs
        self.rng = np.random.default_rng(seed)

        # Two-layer tanh MLP for actor and critic
        scale1 = np.sqrt(1.0 / obs_dim)
        scale2 = np.sqrt(1.0 / hidden_dim)
        self.Wa1 = self.rng.normal(0.0, scale1, (obs_dim, hidden_dim))
        self.ba1 = np.zeros(hidden_dim)
        self.Wa2 = self.rng.normal(0.0, scale2, (hidden_dim, n_actions))
        self.ba2 = np.zeros(n_actions)

        self.Wc1 = self.rng.normal(0.0, scale1, (obs_dim, hidden_dim))
        self.bc1 = np.zeros(hidden_dim)
        self.Wc2 = self.rng.normal(0.0, scale2, (hidden_dim, 1))
        self.bc2 = np.zeros(1)

    def _actor_forward(self, obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h = np.tanh(obs @ self.Wa1 + self.ba1)
        probs = _softmax(h @ self.Wa2 + self.ba2)
        return h, probs

    def _critic_forward(self, obs: np.ndarray) -> Tuple[np.ndarray, float]:
        h = np.tanh(obs @ self.Wc1 + self.bc1)
        val = float((h @ self.Wc2 + self.bc2)[0])
        return h, val

    def action_probs(self, obs: np.ndarray) -> np.ndarray:
        _, probs = self._actor_forward(np.asarray(obs, dtype=float))
        return probs

    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> Tuple[int, float, float]:
        probs = self.action_probs(obs)
        _, value = self._critic_forward(np.asarray(obs, dtype=float))
        if deterministic:
            action = int(np.argmax(probs))
        else:
            action = int(self.rng.choice(self.n_actions, p=probs))
        log_prob = float(np.log(max(probs[action], 1e-12)))
        return action, log_prob, value

    def _compute_gae(
        self,
        rewards: List[float],
        values: List[float],
        dones: List[bool],
    ) -> Tuple[np.ndarray, np.ndarray]:
        T = len(rewards)
        advantages = np.zeros(T, dtype=float)
        gae = 0.0
        for t in reversed(range(T)):
            next_val = 0.0 if (t == T - 1 or dones[t]) else values[t + 1]
            delta = rewards[t] + self.gamma * next_val - values[t]
            gae = delta + self.gamma * self.gae_lambda * (0.0 if dones[t] else gae)
            advantages[t] = gae
        returns = advantages + np.asarray(values, dtype=float)
        std = float(np.std(advantages))
        if std > 1e-6:
            advantages = (advantages - float(np.mean(advantages))) / std
        return advantages, returns

    def update(
        self,
        obs_buf: List[np.ndarray],
        act_buf: List[int],
        old_logp_buf: List[float],
        rew_buf: List[float],
        val_buf: List[float],
        done_buf: List[bool],
    ) -> Dict[str, float]:
        advantages, returns = self._compute_gae(rew_buf, val_buf, done_buf)
        n = len(obs_buf)
        if n == 0:
            return {"policy_obj": 0.0, "value_loss": 0.0}

        last_obj = 0.0
        last_vloss = 0.0

        for _ in range(self.update_epochs):
            g_Wa1 = np.zeros_like(self.Wa1)
            g_ba1 = np.zeros_like(self.ba1)
            g_Wa2 = np.zeros_like(self.Wa2)
            g_ba2 = np.zeros_like(self.ba2)

            g_Wc1 = np.zeros_like(self.Wc1)
            g_bc1 = np.zeros_like(self.bc1)
            g_Wc2 = np.zeros_like(self.Wc2)
            g_bc2 = np.zeros_like(self.bc2)

            obj_sum = 0.0
            vloss_sum = 0.0

            for t in range(n):
                s = obs_buf[t]
                a = act_buf[t]
                adv = float(advantages[t])
                ret = float(returns[t])

                # Actor forward
                ha, probs = self._actor_forward(s)
                prob_a = max(float(probs[a]), 1e-12)
                ratio = float(np.exp(np.log(prob_a) - old_logp_buf[t]))
                obj_sum += ppo_clipped_objective(ratio, adv, self.clip_epsilon)

                # Subgradient of L^CLIP w.r.t. log pi(a|s)
                unclipped = ratio * adv
                clipped_r = float(np.clip(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon))
                clipped = clipped_r * adv
                if (unclipped <= clipped) or (1.0 - self.clip_epsilon <= ratio <= 1.0 + self.clip_epsilon):
                    d_logp = ratio * adv
                else:
                    d_logp = 0.0

                # Softmax + entropy gradient w.r.t. logits (gradient ASCENT)
                one_hot = np.zeros(self.n_actions)
                one_hot[a] = 1.0
                d_logits = d_logp * (one_hot - probs)
                # Entropy bonus derivative: dH/dz_j = -p_j * (log p_j + H)
                log_p = np.log(np.clip(probs, 1e-12, 1.0))
                ent = -float(np.sum(probs * log_p))
                d_logits += self.entropy_coef * (-probs * (log_p + ent))

                g_Wa2 += np.outer(ha, d_logits)
                g_ba2 += d_logits
                d_ha = (d_logits @ self.Wa2.T) * (1.0 - ha ** 2)
                g_Wa1 += np.outer(s, d_ha)
                g_ba1 += d_ha

                # Critic update (minimize MSE)
                hc, val = self._critic_forward(s)
                err = val - ret
                vloss_sum += err * err
                d_val = 2.0 * err
                g_Wc2 += np.outer(hc, np.array([d_val]))
                g_bc2 += np.array([d_val])
                d_hc = (d_val * self.Wc2[:, 0]) * (1.0 - hc ** 2)
                g_Wc1 += np.outer(s, d_hc)
                g_bc1 += d_hc

            scale = 1.0 / n
            # Clip gradients to stabilize updates
            for arr in (g_Wa1, g_ba1, g_Wa2, g_ba2, g_Wc1, g_bc1, g_Wc2, g_bc2):
                norm = float(np.linalg.norm(arr))
                if norm > 5.0:
                    arr *= 5.0 / norm

            self.Wa1 += self.actor_lr * scale * g_Wa1
            self.ba1 += self.actor_lr * scale * g_ba1
            self.Wa2 += self.actor_lr * scale * g_Wa2
            self.ba2 += self.actor_lr * scale * g_ba2

            self.Wc1 -= self.critic_lr * scale * g_Wc1
            self.bc1 -= self.critic_lr * scale * g_bc1
            self.Wc2 -= self.critic_lr * scale * g_Wc2
            self.bc2 -= self.critic_lr * scale * g_bc2

            last_obj = obj_sum * scale
            last_vloss = vloss_sum * scale

        return {"policy_obj": float(last_obj), "value_loss": float(last_vloss)}

    def train(
        self,
        env: SAGINRecoveryEnv,
        episodes: int = 180,
        safety_shield_fn: Optional[object] = None,
    ) -> List[float]:
        """Train PPO across synthetic recovery episodes, returning per-episode rewards."""
        episode_rewards: List[float] = []
        for _ in range(episodes):
            obs = env.reset()
            obs_buf: List[np.ndarray] = []
            act_buf: List[int] = []
            logp_buf: List[float] = []
            rew_buf: List[float] = []
            val_buf: List[float] = []
            done_buf: List[bool] = []
            total_r = 0.0
            done = False
            while not done:
                raw_act, logp, val = self.select_action(obs, deterministic=False)
                exec_act = int(safety_shield_fn(raw_act, env)) if callable(safety_shield_fn) else raw_act
                next_obs, r, done, _ = env.step(exec_act)
                obs_buf.append(obs)
                act_buf.append(raw_act)
                logp_buf.append(logp)
                rew_buf.append(r)
                val_buf.append(val)
                done_buf.append(done)
                obs = next_obs
                total_r += r
            self.update(obs_buf, act_buf, logp_buf, rew_buf, val_buf, done_buf)
            episode_rewards.append(float(total_r))
        return episode_rewards
