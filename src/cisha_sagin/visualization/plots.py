"""Publication-style figure generation clearly marked as SYNTHETIC/ILLUSTRATIVE."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from cisha_sagin.data.preprocessing import MinMaxScalerCustom, split_by_group, validate_and_clean_telemetry
from cisha_sagin.data.synthetic import generate_synthetic_sagin_dataset
from cisha_sagin.detection.anomaly import IsolationForestDetector
from cisha_sagin.detection.clustering import KMeansStateClusterer
from cisha_sagin.detection.xgb_classifier import XGBAttackDetector, binary_logistic_loss, sigmoid
from cisha_sagin.evaluation.experiments import run_e1_to_e6
from cisha_sagin.risk.fusion import four_term_risk, three_term_risk


SYNTH_WATERMARK = "SYNTHETIC / illustrative demonstration only — not measured NS-3 or Raspberry Pi results"


def generate_all_figures(output_dir: str | Path = "outputs", seed: int = 42) -> Dict[str, str]:
    """Generate companion figures mirroring paper Figs. 3-9 plus E1-E6 ablation summary."""
    fig_dir = Path(output_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, str] = {}

    df = generate_synthetic_sagin_dataset(n_scenarios=30, steps_per_scenario=80, seed=seed)
    features = ["packetcount", "latency", "throughput", "packetlossrate", "hopcount", "rssi", "battery"]
    clean_df, _ = validate_and_clean_telemetry(df, feature_columns=features)
    train_df, val_df, test_df = split_by_group(clean_df, seed=seed, holdout_unseen_in_test=True)

    scaler = MinMaxScalerCustom().fit(train_df[features])
    X_train = scaler.transform(train_df[features])
    X_val = scaler.transform(val_df[features])
    X_test = scaler.transform(test_df[features])
    y_train = train_df["attack"].to_numpy(dtype=int)
    y_val = val_df["attack"].to_numpy(dtype=int)
    y_test = test_df["attack"].to_numpy(dtype=int)
    test_fam = test_df["attack_family"].astype(str).tolist()

    # Fig 3 & Fig 4: K-means elbow, silhouette, PCA, and attack rate per cluster
    k_eval = KMeansStateClusterer.evaluate_k_range(X_train, k_range=range(2, 9), seed=seed)
    km = KMeansStateClusterer(n_clusters=3, seed=seed).fit(X_train)
    train_clusters = km.predict(X_train)
    pts_2d, cent_2d = km.pca_projection(X_train)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    axes[0].plot(k_eval["k"], k_eval["inertia"], marker="o", color="#1f77b4")
    axes[0].set_title("Elbow Method (J_KM)")
    axes[0].set_xlabel("K")
    axes[0].set_ylabel("Within-cluster SS")
    axes[0].grid(alpha=0.3)

    axes[1].plot(k_eval["k"], k_eval["silhouette"], marker="s", color="#2ca02c")
    axes[1].set_title("Silhouette Score")
    axes[1].set_xlabel("K")
    axes[1].set_ylabel("Silhouette")
    axes[1].grid(alpha=0.3)

    scatter = axes[2].scatter(pts_2d[:, 0], pts_2d[:, 1], c=train_clusters, s=10, alpha=0.55, cmap="viridis")
    axes[2].scatter(cent_2d[:, 0], cent_2d[:, 1], marker="X", s=110, c="black", label="centroids")
    axes[2].set_title("Network-State Clusters (PCA View)")
    axes[2].set_xlabel("PC1")
    axes[2].set_ylabel("PC2")
    axes[2].legend(loc="best")
    axes[2].grid(alpha=0.3)
    fig.suptitle(f"Fig. 3 Companion: K-Means Network-State Clustering\n{SYNTH_WATERMARK}", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    p3 = fig_dir / "fig3_kmeans_clustering.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved["fig3"] = str(p3)

    rates = KMeansStateClusterer.attack_rate_per_cluster(train_clusters, y_train)
    overall_rate = float(np.mean(y_train))
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.bar(list(rates.keys()), list(rates.values()), color=["#4c78a8", "#f58518", "#54a24b"])
    ax.axhline(overall_rate, linestyle="--", color="black", label=f"overall attack rate ({overall_rate:.2f})")
    ax.set_xlabel("Cluster ID (unsupervised operating state)")
    ax.set_ylabel("Fraction labeled attack")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Fig. 4 Companion: Clusters != Attack Labels\n{SYNTH_WATERMARK}", fontsize=9.5)
    ax.legend(loc="best")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p4 = fig_dir / "fig4_cluster_attack_rate.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved["fig4"] = str(p4)

    # Fig 5: XGBoost objective components
    raw_a = np.linspace(-6, 6, 300)
    probs_curve = np.linspace(0.01, 0.99, 300)
    w_curve = np.linspace(-3, 3, 300)
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.8))
    axes[0].plot(raw_a, sigmoid(raw_a), color="#1f77b4")
    axes[0].axhline(0.5, ls=":", color="gray")
    axes[0].set_title("Sigmoid Link")
    axes[0].set_xlabel("raw score sum f_m(x)")
    axes[0].set_ylabel("p_hat")
    axes[0].grid(alpha=0.3)

    axes[1].plot(probs_curve, [binary_logistic_loss(1.0, p) for p in probs_curve], label="y=1: -log(p)")
    axes[1].plot(probs_curve, [binary_logistic_loss(0.0, p) for p in probs_curve], label="y=0: -log(1-p)")
    axes[1].set_title("Binary Logistic Loss")
    axes[1].set_xlabel("p_hat")
    axes[1].set_ylabel("loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    for lam in (0.0, 1.0, 5.0):
        axes[2].plot(w_curve, 0.5 * lam * (w_curve ** 2), label=f"lambda={int(lam)}")
    axes[2].set_title("Leaf Regularization (lambda/2 * w^2)")
    axes[2].set_xlabel("leaf weight w_j")
    axes[2].set_ylabel("penalty")
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    fig.suptitle(f"Fig. 5 Companion: XGBoost Objective Components\n{SYNTH_WATERMARK}", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    p5 = fig_dir / "fig5_xgboost_objective.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved["fig5"] = str(p5)

    # Fig 6 & Fig 7: Known-attack ROC/PR/CM + open-set complementarity
    X_train_km = km.augment_features(X_train)
    X_val_km = km.augment_features(X_val)
    X_test_km = km.augment_features(X_test)
    xgb = XGBAttackDetector(seed=seed, calibrate=True).fit(X_train_km, y_train, X_val_km, y_val)
    iso = IsolationForestDetector(max_samples=min(256, int(np.sum(y_train == 0))), seed=seed).fit(
        X_train[y_train == 0], X_val[y_val == 0]
    )
    p_test = xgb.predict_proba(X_test_km)
    pred_test = xgb.predict(X_test_km)
    s_test = iso.anomaly_score(X_test)
    if_pred = iso.predict(X_test)

    unseen_mask = np.array([fam.startswith("unseen_") for fam in test_fam], dtype=bool)
    known_mask = ~unseen_mask
    fpr_c, tpr_c, _ = roc_curve(y_test[known_mask], p_test[known_mask])
    prec_c, rec_c, _ = precision_recall_curve(y_test[known_mask], p_test[known_mask])
    tp = int(np.sum((pred_test[known_mask] == 1) & (y_test[known_mask] == 1)))
    tn = int(np.sum((pred_test[known_mask] == 0) & (y_test[known_mask] == 0)))
    fp = int(np.sum((pred_test[known_mask] == 1) & (y_test[known_mask] == 0)))
    fn = int(np.sum((pred_test[known_mask] == 0) & (y_test[known_mask] == 1)))

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
    axes[0].plot(fpr_c, tpr_c, color="#1f77b4", lw=2)
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set_title("ROC (Known Attacks Split)")
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    axes[0].grid(alpha=0.3)

    axes[1].plot(rec_c, prec_c, color="#2ca02c", lw=2)
    axes[1].set_title("Precision-Recall")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].grid(alpha=0.3)

    cm = np.array([[tn, fp], [fn, tp]])
    axes[2].imshow(cm, cmap="Blues")
    cm_thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for r in range(2):
        for c in range(2):
            txt_color = "white" if cm[r, c] > cm_thresh else "black"
            axes[2].text(c, r, str(cm[r, c]), ha="center", va="center", color=txt_color, fontsize=12, fontweight="bold")
    axes[2].set_xticks([0, 1])
    axes[2].set_xticklabels(["benign", "attack"])
    axes[2].set_yticks([0, 1])
    axes[2].set_yticklabels(["benign", "attack"])
    axes[2].set_xlabel("Predicted")
    axes[2].set_ylabel("True")
    axes[2].set_title(f"Confusion Matrix (tau_c={xgb.threshold:.2f})")
    fig.suptitle(f"Fig. 6 Companion: Known-Attack Classifier Metrics\n{SYNTH_WATERMARK}", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    p6 = fig_dir / "fig6_classifier_metrics.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved["fig6"] = str(p6)

    benign_mask = y_test == 0
    known_atk_mask = (y_test == 1) & (~unseen_mask)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    axes[0].scatter(p_test[benign_mask], s_test[benign_mask], s=10, alpha=0.45, label="benign")
    axes[0].scatter(p_test[known_atk_mask], s_test[known_atk_mask], s=12, alpha=0.55, label="known attack")
    if np.any(unseen_mask):
        axes[0].scatter(p_test[unseen_mask], s_test[unseen_mask], s=20, marker="s", color="black", label="unseen attack (synth)")
    axes[0].axvline(xgb.threshold, ls=":", color="gray")
    axes[0].axhline(iso.threshold, ls=":", color="gray")
    axes[0].set_xlabel("XGBoost attack prob p_i")
    axes[0].set_ylabel("IF anomaly score s_a")
    axes[0].set_title("Complementary Detectors")
    axes[0].legend(loc="best", fontsize=8)
    axes[0].grid(alpha=0.3)

    if np.any(unseen_mask):
        u_xgb = float(np.mean(pred_test[unseen_mask]))
        u_if = float(np.mean(if_pred[unseen_mask]))
        u_union = float(np.mean((pred_test[unseen_mask] == 1) | (if_pred[unseen_mask] == 1)))
    else:
        u_xgb = u_if = u_union = 0.0
    axes[1].bar(["XGBoost only", "IF only", "XGB U IF"], [u_xgb, u_if, u_union], color=["#4c78a8", "#f58518", "#54a24b"])
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Fraction of unseen attacks flagged")
    axes[1].set_title("Open-Set Detection Benefit (Synthetic)")
    axes[1].grid(axis="y", alpha=0.3)
    fig.suptitle(f"Fig. 7 Companion: Hybrid Known + Open-Set Detection (E3)\n{SYNTH_WATERMARK}", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    p7 = fig_dir / "fig7_open_set_complementarity.png"
    fig.savefig(p7, dpi=150)
    plt.close(fig)
    saved["fig7"] = str(p7)

    # Fig 8: Three-term risk fusion heatmaps
    grid = np.linspace(0.0, 1.0, 100)
    PP, AA = np.meshgrid(grid, grid)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.8), sharey=True)
    for ax, b_val in zip(axes, (0.0, 0.5, 1.0)):
        RR = np.vectorize(lambda p, a: three_term_risk(p, a, b_val))(PP, AA)
        im = ax.contourf(PP, AA, RR, levels=np.linspace(0, 1, 21), cmap="RdYlGn_r")
        ax.contour(PP, AA, RR, levels=[0.35, 0.65], colors=["black", "black"], linestyles=["--", "-"])
        ax.set_title(f"b_i = {b_val}")
        ax.set_xlabel("attack prob p_i")
    axes[0].set_ylabel("anomaly score a_i")
    cax = fig.add_axes([0.90, 0.14, 0.02, 0.66])
    fig.colorbar(im, cax=cax, label="Risk R_i(t)")
    fig.suptitle(f"Fig. 8 Companion: Three-Term Risk Fusion Surfaces\n{SYNTH_WATERMARK}", fontsize=10)
    fig.subplots_adjust(left=0.07, right=0.87, bottom=0.14, top=0.80, wspace=0.18)
    p8 = fig_dir / "fig8_risk_fusion_three_term.png"
    fig.savefig(p8, dpi=150)
    plt.close(fig)
    saved["fig8"] = str(p8)

    # Fig 9: Four-term stacked risk breakdown & response zones
    scenarios = [
        ("Benign\nlink", 0.05, 0.15, 0.00, 0.05),
        ("Congestion\n(high lat)", 0.15, 0.45, 0.00, 0.10),
        ("Known\nattack", 0.95, 0.60, 1.00, 0.10),
        ("Unseen\nattack", 0.15, 0.80, 0.75, 0.20),
        ("Stale\ntelemetry", 0.10, 0.30, 0.00, 0.90),
    ]
    labels = [s[0] for s in scenarios]
    cp = np.array([0.4 * s[1] for s in scenarios])
    cs = np.array([0.3 * s[2] for s in scenarios])
    ce = np.array([0.2 * s[3] for s in scenarios])
    cf = np.array([0.1 * s[4] for s in scenarios])
    totals = [four_term_risk(s[1], s[2], s[3], s[4]) for s in scenarios]

    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    x = np.arange(len(labels))
    ax.bar(x, cp, label="w_c * p_i (XGB)")
    ax.bar(x, cs, bottom=cp, label="w_a * s_i (IF)")
    ax.bar(x, ce, bottom=cp + cs, label="w_e * e_i (sec evidence)")
    ax.bar(x, cf, bottom=cp + cs + ce, label="w_f * f_i (staleness)")
    ax.axhline(0.35, ls="--", color="black", lw=1.0, label="tau_L = 0.35")
    ax.axhline(0.65, ls="-", color="red", lw=1.2, label="tau_H = 0.65")
    for idx, tot in enumerate(totals):
        ax.text(idx, tot + 0.02, f"{tot:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Four-term Risk R_i")
    ax.set_title(f"Fig. 9 Companion: Four-Term Risk Fusion (Failed MAC Hard-Rejects Bypass R)\n{SYNTH_WATERMARK}", fontsize=9.5)
    ax.legend(loc="upper left", ncol=2, fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p9 = fig_dir / "fig9_risk_fusion_four_term.png"
    fig.savefig(p9, dpi=150)
    plt.close(fig)
    saved["fig9"] = str(p9)

    # E1-E6 synthetic recovery comparison chart
    exp = run_e1_to_e6(output_dir=output_dir)
    rec_ids = ["E1", "E4", "E5", "E6"]
    pdr_vals = [exp["configurations"][cid]["recovery"]["pdr_pct"] for cid in rec_ids]
    lat_vals = [exp["configurations"][cid]["recovery"]["latency_ms"] for cid in rec_ids]
    uq_vals = [exp["configurations"][cid]["recovery"]["uq_pct"] for cid in rec_ids]

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.9))
    bars0 = axes[0].bar(rec_ids, pdr_vals, color=["#bab0ac", "#4c78a8", "#f58518", "#54a24b"])
    axes[0].set_ylim(0, 110)
    axes[0].set_ylabel("Mean PDR (%)")
    axes[0].set_title("Packet Delivery Ratio (Higher Better)")
    axes[0].grid(axis="y", alpha=0.3)
    for b, v in zip(bars0, pdr_vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", fontsize=8.5)

    bars1 = axes[1].bar(rec_ids, lat_vals, color=["#bab0ac", "#4c78a8", "#f58518", "#54a24b"])
    axes[1].set_ylim(0, max(lat_vals) * 1.22)
    axes[1].set_ylabel("Mean Latency (ms)")
    axes[1].set_title("End-to-End Latency (Lower Better)")
    axes[1].grid(axis="y", alpha=0.3)
    for b, v in zip(bars1, lat_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}", ha="center", fontsize=8.5)

    bars2 = axes[2].bar(rec_ids, uq_vals, color=["#bab0ac", "#4c78a8", "#f58518", "#54a24b"])
    axes[2].set_ylim(0, max(10.0, max(uq_vals) + 5.0))
    axes[2].set_ylabel("Unnecessary Quarantine U_q (%)")
    axes[2].set_title("Unnecessary Quarantine (Lower Better)")
    axes[2].grid(axis="y", alpha=0.3)
    for b, v in zip(bars2, uq_vals):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}%", ha="center", fontsize=8.5)

    fig.suptitle(f"E1 vs E4 vs E5 vs E6 Ablation (Synthetic Demo MDP)\n{SYNTH_WATERMARK}", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    pe = fig_dir / "e1_e6_synthetic_ablation.png"
    fig.savefig(pe, dpi=150)
    plt.close(fig)
    saved["e1_e6"] = str(pe)

    return saved
