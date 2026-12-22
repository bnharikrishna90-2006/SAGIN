#!/usr/bin/env python3
"""Generate companion figures mirroring Figs. 3-9 + E1-E6 synthetic ablation."""

from __future__ import annotations

import argparse

from cisha_sagin.visualization.plots import generate_all_figures


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate CISHA-SAGIN synthetic companion figures.")
    parser.add_argument("--output-dir", default="outputs", help="Output base directory.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    saved = generate_all_figures(output_dir=args.output_dir, seed=args.seed)
    for key, path in saved.items():
        print(f"Generated {key}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
