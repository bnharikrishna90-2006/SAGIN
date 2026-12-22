"""Configuration loading and reproducibility metadata helpers."""

from __future__ import annotations

import platform
import sys
from pathlib import Path
from typing import Any, Dict

import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> Dict[str, Any]:
    """Load a YAML configuration file and validate core weight invariants."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Configuration at {cfg_path} must be a mapping.")
    _validate_weights(cfg)
    return cfg


def _validate_weights(cfg: Dict[str, Any]) -> None:
    rf = cfg.get("risk_fusion", {})
    for key in ("three_term_weights", "four_term_weights"):
        if key in rf:
            weights = rf[key]
            if any(v < 0 for v in weights.values()):
                raise ValueError(f"{key} contains negative weight: {weights}")
            total = sum(weights.values())
            if abs(total - 1.0) > 1e-6:
                raise ValueError(f"{key} must sum to 1.0, got {total:.6f}")
    fo = cfg.get("failover", {})
    if "weights" in fo:
        weights = fo["weights"]
        if any(v < 0 for v in weights.values()):
            raise ValueError(f"failover.weights contains negative weight: {weights}")
        total = sum(weights.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"failover.weights must sum to 1.0, got {total:.6f}")


def collect_environment_metadata(seed: int) -> Dict[str, Any]:
    """Capture software versions and seed for Requirement R10 (reproducibility)."""
    versions: Dict[str, str] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for mod_name in ("numpy", "pandas", "sklearn", "xgboost", "scipy", "matplotlib"):
        try:
            mod = __import__(mod_name)
            versions[mod_name] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[mod_name] = "not_installed"
        except Exception as exc:
            versions[mod_name] = f"unavailable ({type(exc).__name__})"
    return {
        "seed": seed,
        "versions": versions,
    }
