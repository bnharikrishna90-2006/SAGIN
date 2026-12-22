#!/usr/bin/env python3
"""Run E1-E6 synthetic benchmark and export reproducibility artifacts."""

from __future__ import annotations

import argparse

from cisha_sagin.evaluation.experiments import run_e1_to_e6


def main() -> int:
    parser = argparse.ArgumentParser(description="Run CISHA-SAGIN E1-E6 synthetic experiments.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config file.")
    parser.add_argument("--output-dir", default="outputs", help="Directory to write results.")
    args = parser.parse_args()

    res = run_e1_to_e6(config_path=args.config, output_dir=args.output_dir)
    print(f"[NOTE] {res['disclaimer']}\n")
    for cid in ("E1", "E2", "E3", "E4", "E5", "E6"):
        entry = res["configurations"][cid]
        det = entry["detection"]
        rec = entry["recovery"]
        det_str = f"P={det['precision']:.4f} R={det['recall']:.4f} F1={det['f1']:.4f} FPR={det['fpr']*100:.2f}%" if det else "det=–"
        rec_str = f"PDR={rec['pdr_pct']:.2f}% Lat={rec['latency_ms']:.1f}ms Uq={rec['uq_pct']:.2f}%" if rec else "rec=–"
        print(f"{cid} | {det_str:<46} | {rec_str}")
    print("\nOpen-set unseen attack recall:", res["unseen_attack_recall"])
    print("Saved results to outputs/results/e1_e6_synthetic_results.json and .md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
