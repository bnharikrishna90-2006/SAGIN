"""Progressive E1-E6 evaluation suite (Table V) on clearly labeled SYNTHETIC demo data.

IMPORTANT:
    All metrics written by this module are produced on synthetic telemetry and
    the lightweight NumPy recovery MDP. They demonstrate end-to-end reproducibility
    and are NOT measured NS-3 simulation or Raspberry Pi hardware results.
    Paper Table VI entries requiring hardware/NS-3 remain marked TBD.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from cisha_sagin.config import collect_environment_metadata, load_config
from cisha_sagin.data.preprocessing import (
    MinMaxScalerCustom,
    RobustScalerCustom,
    split_by_group,
    validate_and_clean_telemetry,
)
from cisha_sagin.data.synthetic import generate_synthetic_sagin_dataset
from cisha_sagin.detection.anomaly import IsolationForestDetector
from cisha_sagin.detection.clustering import KMeansStateClusterer
from cisha_sagin.detection.xgb_classifier import XGBAttackDetector
from cisha_sagin.evaluation.metrics import classification_metrics_from_arrays
from cisha_sagin.models import NodeRole
from cisha_sagin.recovery.env import RecoveryAction, SAGINRecoveryEnv
from cisha_sagin.recovery.ppo import ConstrainedPPOAgent
from cisha_sagin.recovery.safety_shield import (
    DeterministicRecoveryPolicy,
    SafetyContext,
    SafetyShield,
)
from cisha_sagin.risk.fusion import RiskFusionEngine


def _eval_recovery_policy(
    policy_name: str,
    seed: int,
    n_eval_episodes: int,
    shield: SafetyShield | None = None,
    ppo_agent: ConstrainedPPOAgent | None = None,
    det_policy: DeterministicRecoveryPolicy | None = None,
    use_unshielded_baseline: bool = False,
) -> Dict[str, float]:
    """Evaluate a recovery policy on a fixed suite of synthetic scenarios."""
    env = SAGINRecoveryEnv(max_steps=25, persistence_target=3, seed=seed)
    scenarios = ["benign", "congestion", "known_attack", "unseen_attack"]
    pdrs: List[float] = []
    latencies: List[float] = []
    rec_times: List[float] = []
    benign_q = 0
    total_q = 0
    unsafe_attempts = 0
    blocked = 0

    for ep in range(n_eval_episodes):
        sc = scenarios[ep % len(scenarios)]
        obs = env.reset(scenario=sc)
        done = False
        last_pdr = 0.0
        last_lat = 0.0
        while not done:
            if use_unshielded_baseline:
                act = int(RecoveryAction.NO_OP)
            elif ppo_agent is not None:
                act, _, _ = ppo_agent.select_action(obs, deterministic=True)
            elif det_policy is not None:
                act = int(det_policy.act(obs))
            else:
                act = int(RecoveryAction.NO_OP)

            if shield is not None:
                ctx = SafetyContext(
                    actor_role=NodeRole.COMMANDER,
                    message_epoch=1,
                    current_epoch=1,
                    risk_score=float(obs[0]),
                    anomaly_score=float(obs[1]),
                    persistence_windows=env.persistence,
                    required_persistence=env.persistence_target,
                    alt_route_exists=env.alt_route,
                    delivery_verified=env.route_verified,
                    battery_percent=float(obs[5] * 100.0),
                    is_authorized=True,
                    within_scope=True,
                )
                decision = shield.validate(RecoveryAction(act), ctx)
                if not decision.approved:
                    blocked += 1
                exec_act = int(decision.executed_action)
            else:
                exec_act = act

            obs, _r, done, info = env.step(exec_act)
            last_pdr = info["pdr"]
            last_lat = info["latency_ms"]
            if info["unsafe_attempt"]:
                unsafe_attempts += 1

        pdrs.append(last_pdr * 100.0)
        latencies.append(last_lat)
        if info["recovery_steps"] is not None:
            rec_times.append(info["recovery_steps"])
        if info["quarantined"]:
            total_q += 1
            if not info["is_attack"]:
                benign_q += 1

    return {
        "pdr_pct": round(float(np.mean(pdrs)), 2),
        "latency_ms": round(float(np.mean(latencies)), 2),
        "t_rec_steps": round(float(np.mean(rec_times)), 2) if rec_times else None,
        "uq_pct": round((benign_q / total_q) * 100.0, 2) if total_q > 0 else 0.0,
        "unsafe_attempts": float(unsafe_attempts),
        "shield_blocks": float(blocked),
    }


def _shield_wrapper_for_training(raw_act: int, env: SAGINRecoveryEnv) -> int:
    shield = SafetyShield(risk_threshold=0.65, required_persistence=env.persistence_target)
    ctx = SafetyContext(
        actor_role=NodeRole.COMMANDER,
        message_epoch=1,
        current_epoch=1,
        risk_score=env.risk,
        anomaly_score=env.anomaly,
        persistence_windows=env.persistence,
        required_persistence=env.persistence_target,
        alt_route_exists=env.alt_route,
        delivery_verified=env.route_verified,
        battery_percent=env.battery * 100.0,
        is_authorized=True,
        within_scope=True,
    )
    return int(shield.validate(RecoveryAction(raw_act), ctx).executed_action)


def run_e1_to_e6(config_path: str | Path | None = None, output_dir: str | Path = "outputs") -> Dict[str, Any]:
    """Execute configurations E1-E6 on synthetic scenario-grouped telemetry and save artifacts."""
    cfg = load_config(config_path)
    seed = int(cfg["seed"])
    features = list(cfg["data"]["feature_columns"])
    label_col = cfg["data"]["label_column"]

    raw_df = generate_synthetic_sagin_dataset(
        n_scenarios=int(cfg["synthetic"]["n_scenarios"]),
        steps_per_scenario=int(cfg["synthetic"]["steps_per_scenario"]),
        seed=seed,
        include_unseen_attack_in_test=bool(cfg["synthetic"]["include_unseen_attack_in_test"]),
        include_congestion_scenarios=bool(cfg["synthetic"]["include_congestion_scenarios"]),
    )
    clean_df, val_report = validate_and_clean_telemetry(raw_df, feature_columns=features, label_column=label_col)
    train_df, val_df, test_df = split_by_group(
        clean_df,
        group_col="scenario_id",
        train_ratio=float(cfg["data"]["train_ratio"]),
        val_ratio=float(cfg["data"]["val_ratio"]),
        test_ratio=float(cfg["data"]["test_ratio"]),
        seed=seed,
        holdout_unseen_in_test=True,
    )

    scaler = (
        RobustScalerCustom()
        if cfg["data"]["scaler"] == "robust"
        else MinMaxScalerCustom()
    )
    X_train = scaler.fit_transform(train_df[features])
    X_val = scaler.transform(val_df[features])
    X_test = scaler.transform(test_df[features])

    y_train = train_df[label_col].to_numpy(dtype=int)
    y_val = val_df[label_col].to_numpy(dtype=int)
    y_test = test_df[label_col].to_numpy(dtype=int)
    test_families = test_df["attack_family"].astype(str).tolist()
    unseen_mask = np.array([fam.startswith("unseen_") for fam in test_families], dtype=bool)

    # Stage 2a: K-means operating-state clustering (trained on train only)
    km = KMeansStateClusterer(
        n_clusters=int(cfg["clustering"]["default_k"]),
        seed=seed,
        n_init=int(cfg["clustering"]["n_init"]),
    ).fit(X_train)
    X_train_km = km.augment_features(X_train)
    X_val_km = km.augment_features(X_val)
    X_test_km = km.augment_features(X_test)

    # E2: K-means + XGBoost (uncalibrated)
    t0 = time.perf_counter()
    xgb_e2 = XGBAttackDetector(
        n_estimators=int(cfg["xgboost"]["n_estimators"]),
        max_depth=int(cfg["xgboost"]["max_depth"]),
        learning_rate=float(cfg["xgboost"]["learning_rate"]),
        subsample=float(cfg["xgboost"]["subsample"]),
        colsample_bytree=float(cfg["xgboost"]["colsample_bytree"]),
        reg_lambda=float(cfg["xgboost"]["reg_lambda"]),
        gamma=float(cfg["xgboost"]["gamma"]),
        seed=seed,
        calibrate=False,
    ).fit(X_train_km, y_train, X_val_km, y_val, target_max_fpr=float(cfg["xgboost"]["target_max_fpr"]))
    e2_probs = xgb_e2.predict_proba(X_test_km)
    e2_pred = xgb_e2.predict(X_test_km)
    e2_latency_ms = (time.perf_counter() - t0) * 1000.0
    e2_det = classification_metrics_from_arrays(y_test, e2_pred, probs=e2_probs)

    # E3: XGBoost (calibrated) + Isolation Forest (open-set)
    xgb_e3 = XGBAttackDetector(
        n_estimators=int(cfg["xgboost"]["n_estimators"]),
        max_depth=int(cfg["xgboost"]["max_depth"]),
        learning_rate=float(cfg["xgboost"]["learning_rate"]),
        subsample=float(cfg["xgboost"]["subsample"]),
        colsample_bytree=float(cfg["xgboost"]["colsample_bytree"]),
        reg_lambda=float(cfg["xgboost"]["reg_lambda"]),
        gamma=float(cfg["xgboost"]["gamma"]),
        seed=seed,
        calibrate=True,
        calibration_method=str(cfg["xgboost"]["calibration_method"]),
    ).fit(X_train_km, y_train, X_val_km, y_val, target_max_fpr=float(cfg["xgboost"]["target_max_fpr"]))
    e3_probs = xgb_e3.predict_proba(X_test_km)
    e3_xgb_pred = xgb_e3.predict(X_test_km)

    iso = IsolationForestDetector(
        n_estimators=int(cfg["isolation_forest"]["n_estimators"]),
        max_samples=min(int(cfg["isolation_forest"]["max_samples"]), int(np.sum(y_train == 0))),
        seed=seed,
        threshold_quantile=float(cfg["isolation_forest"]["threshold_quantile"]),
    ).fit(X_train[y_train == 0], X_val[y_val == 0])
    e3_scores = iso.anomaly_score(X_test)
    e3_if_pred = iso.predict(X_test)
    e3_union_pred = ((e3_xgb_pred == 1) | (e3_if_pred == 1)).astype(int)
    e3_det = classification_metrics_from_arrays(y_test, e3_union_pred, probs=e3_probs)
    unseen_recall_xgb = float(np.mean(e3_xgb_pred[unseen_mask])) if np.any(unseen_mask) else 0.0
    unseen_recall_if = float(np.mean(e3_if_pred[unseen_mask])) if np.any(unseen_mask) else 0.0
    unseen_recall_union = float(np.mean(e3_union_pred[unseen_mask])) if np.any(unseen_mask) else 0.0

    # Risk fusion summary for E6 detection row (no hard-rejects in static CSV)
    rf_cfg = cfg["risk_fusion"]
    engine = RiskFusionEngine(
        mode=str(rf_cfg["mode"]),
        tau_low=float(rf_cfg["tau_low"]),
        tau_high=float(rf_cfg["tau_high"]),
        three_weights=dict(rf_cfg["three_term_weights"]),
        four_weights=dict(rf_cfg["four_term_weights"]),
    )
    e6_risks = np.array(
        [
            engine.assess(
                prob_attack=float(p),
                anomaly_score=float(s),
                behavioral_or_security_risk=0.6 if (p >= xgb_e3.threshold or s >= iso.threshold) else 0.05,
                staleness_risk=0.05,
                mac_verified=True,
            ).score
            for p, s in zip(e3_probs, e3_scores)
        ]
    )
    # Flag enhanced/containment risk zone as alert in detection summary
    e6_det = classification_metrics_from_arrays(
        y_test, (e6_risks >= float(rf_cfg["tau_low"])).astype(int), probs=e6_risks
    )

    # Recovery evaluations (E1, E4, E5, E6)
    e1_rec = _eval_recovery_policy("E1", seed=seed + 10, n_eval_episodes=40, use_unshielded_baseline=True)

    det_policy = DeterministicRecoveryPolicy(
        tau_low=float(rf_cfg["tau_low"]),
        tau_high=float(rf_cfg["tau_high"]),
        persistence_target=int(cfg["recovery"]["persistence_windows"]),
    )
    e4_shield = SafetyShield(
        risk_threshold=float(cfg["recovery"]["risk_threshold"]),
        required_persistence=int(cfg["recovery"]["persistence_windows"]),
        min_battery_percent=float(cfg["recovery"]["min_battery_percent"]),
    )
    e4_rec = _eval_recovery_policy("E4", seed=seed + 10, n_eval_episodes=40, shield=e4_shield, det_policy=det_policy)

    ppo_cfg = cfg["ppo"]
    ppo_agent = ConstrainedPPOAgent(
        hidden_dim=int(ppo_cfg["hidden_dim"]),
        clip_epsilon=float(ppo_cfg["clip_epsilon"]),
        gamma=float(ppo_cfg["gamma"]),
        gae_lambda=float(ppo_cfg["gae_lambda"]),
        actor_lr=float(ppo_cfg["actor_lr"]),
        critic_lr=float(ppo_cfg["critic_lr"]),
        entropy_coef=float(ppo_cfg["entropy_coef"]),
        update_epochs=int(ppo_cfg["update_epochs"]),
        seed=seed,
    )
    train_env = SAGINRecoveryEnv(
        max_steps=int(ppo_cfg["max_steps_per_episode"]),
        persistence_target=int(cfg["recovery"]["persistence_windows"]),
        seed=seed,
    )
    rewards_history = ppo_agent.train(
        train_env,
        episodes=int(ppo_cfg["total_episodes"]),
        safety_shield_fn=_shield_wrapper_for_training,
    )

    e5_shield = SafetyShield(
        risk_threshold=float(cfg["recovery"]["risk_threshold"]),
        required_persistence=int(cfg["recovery"]["persistence_windows"]),
        min_battery_percent=float(cfg["recovery"]["min_battery_percent"]),
    )
    e5_rec = _eval_recovery_policy("E5", seed=seed + 10, n_eval_episodes=40, shield=e5_shield, ppo_agent=ppo_agent)

    # E6 combines full detection + four-term risk + PPO + safety shield
    e6_shield = SafetyShield(
        risk_threshold=float(cfg["recovery"]["risk_threshold"]),
        required_persistence=int(cfg["recovery"]["persistence_windows"]),
        min_battery_percent=float(cfg["recovery"]["min_battery_percent"]),
    )
    e6_rec = _eval_recovery_policy("E6", seed=seed + 10, n_eval_episodes=40, shield=e6_shield, ppo_agent=ppo_agent)

    results = {
        "disclaimer": (
            "SYNTHETIC/ILLUSTRATIVE DEMO RESULTS ONLY. "
            "Not measured NS-3 simulation or Raspberry Pi hardware results. "
            "Paper Table VI entries remain TBD until hardware/NS-3 experiments run."
        ),
        "reproducibility": {
            **collect_environment_metadata(seed),
            "config_version": cfg.get("config_version", "unknown"),
            "features": features,
            "classifier_backend": {
                "E2": xgb_e2.backend_name,
                "E3": xgb_e3.backend_name,
            },
            "split_rows": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
            "split_scenarios": {
                "train": int(train_df["scenario_id"].nunique()),
                "val": int(val_df["scenario_id"].nunique()),
                "test": int(test_df["scenario_id"].nunique()),
            },
            "validation_report": val_report.__dict__,
            "thresholds": {
                "xgb_e2_tau_c": xgb_e2.threshold,
                "xgb_e3_tau_c": xgb_e3.threshold,
                "isolation_forest_tau_a": round(iso.threshold, 4),
                "risk_tau_low": rf_cfg["tau_low"],
                "risk_tau_high": rf_cfg["tau_high"],
            },
            "e2_train_eval_wall_ms": round(e2_latency_ms, 2),
        },
        "unseen_attack_recall": {
            "n_unseen_test_rows": int(np.sum(unseen_mask)),
            "xgb_only": round(unseen_recall_xgb, 4),
            "isolation_forest_only": round(unseen_recall_if, 4),
            "xgb_union_if": round(unseen_recall_union, 4),
        },
        "ppo_training_summary": {
            "episodes": len(rewards_history),
            "mean_reward_first_20": round(float(np.mean(rewards_history[:20])), 3),
            "mean_reward_last_20": round(float(np.mean(rewards_history[-20:])), 3),
        },
        "configurations": {
            "E1": {"name": "Conventional routing (no defense)", "detection": None, "recovery": e1_rec},
            "E2": {"name": "K-means + XGBoost", "detection": _round_dict(e2_det), "recovery": None},
            "E3": {"name": "XGBoost (calibrated) + Isolation Forest", "detection": _round_dict(e3_det), "recovery": None},
            "E4": {"name": "Hybrid coordination + deterministic rules + shield", "detection": _round_dict(e3_det), "recovery": e4_rec},
            "E5": {"name": "Hybrid coordination + PPO + safety shield", "detection": _round_dict(e3_det), "recovery": e5_rec},
            "E6": {"name": "Complete CISHA-SAGIN (synthetic demo)", "detection": _round_dict(e6_det), "recovery": e6_rec},
        },
    }

    out_dir = Path(output_dir) / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "e1_e6_synthetic_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    (out_dir / "e1_e6_synthetic_summary.md").write_text(
        _format_markdown_summary(results), encoding="utf-8"
    )
    return results


def _round_dict(d: Dict[str, float]) -> Dict[str, float]:
    return {k: round(float(v), 4) for k, v in d.items()}


def _format_markdown_summary(results: Dict[str, Any]) -> str:
    lines = [
        "# E1–E6 Synthetic Demo Results",
        "",
        f"> **Disclaimer:** {results['disclaimer']}",
        "",
        "| Config | Description | Precision | Recall | F1 | FPR (%) | PDR (%) | Latency (ms) | T_rec (steps) | U_q (%) | Shield Blocks |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cid in ("E1", "E2", "E3", "E4", "E5", "E6"):
        entry = results["configurations"][cid]
        det = entry["detection"]
        rec = entry["recovery"]
        prec = f"{det['precision']:.4f}" if det else "–"
        recall = f"{det['recall']:.4f}" if det else "–"
        f1 = f"{det['f1']:.4f}" if det else "–"
        fpr = f"{det['fpr'] * 100.0:.2f}" if det else "–"
        pdr = f"{rec['pdr_pct']:.2f}" if rec else "–"
        lat = f"{rec['latency_ms']:.2f}" if rec else "–"
        trec = f"{rec['t_rec_steps']:.2f}" if (rec and rec["t_rec_steps"] is not None) else "–"
        uq = f"{rec['uq_pct']:.2f}" if rec else "–"
        sblk = f"{int(rec['shield_blocks'])}" if rec else "–"
        lines.append(
            f"| {cid} | {entry['name']} | {prec} | {recall} | {f1} | {fpr} | {pdr} | {lat} | {trec} | {uq} | {sblk} |"
        )

    u = results["unseen_attack_recall"]
    lines.extend(
        [
            "",
            "## Open-Set Unseen Attack Recall (Synthetic Held-Out Family)",
            "",
            f"- Unseen test rows: `{u['n_unseen_test_rows']}`",
            f"- XGBoost only: `{u['xgb_only'] * 100.0:.2f}%`",
            f"- Isolation Forest only: `{u['isolation_forest_only'] * 100.0:.2f}%`",
            f"- Union (XGBoost OR Isolation Forest): `{u['xgb_union_if'] * 100.0:.2f}%`",
            "",
            "## Reproducibility Metadata (R10)",
            "",
            f"- Seed: `{results['reproducibility']['seed']}`",
            f"- Classifier backend: `{results['reproducibility']['classifier_backend']}`",
            f"- Splits (rows): `{results['reproducibility']['split_rows']}`",
            f"- Splits (scenarios): `{results['reproducibility']['split_scenarios']}`",
            f"- Thresholds: `{results['reproducibility']['thresholds']}`",
        ]
    )
    return "\n".join(lines) + "\n"
