"""Configuration and held-out dataset loader for the dashboard backend."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

DASHBOARD_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DASHBOARD_DIR.parent
CONFIG_DIR = DASHBOARD_DIR / "config"
DATA_DIR = DASHBOARD_DIR / "data"
MODEL_DIR = REPO_ROOT / "models" / "v3" / "final"

LIMIT_KEYS = (
    "cht_c_max",
    "egt_c_max",
    "oil_press_psi_min",
    "oil_temp_c_max",
    "vibration_g_max",
)


def load_limits(config_dir: Path = CONFIG_DIR) -> dict[str, float | None]:
    """Load team-configured limits dynamically; empty/missing stays None."""
    path = config_dir / "limits.yaml"
    if not path.exists():
        return {k: None for k in LIMIT_KEYS}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out: dict[str, float | None] = {}
    for k in LIMIT_KEYS:
        val = raw.get(k)
        out[k] = float(val) if val is not None else None
    return out


def load_advisories(config_dir: Path = CONFIG_DIR) -> dict[str, Any]:
    path = config_dir / "advisories.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_cusum_config(config_dir: Path = CONFIG_DIR) -> dict[str, Any]:
    return load_json(config_dir / "cusum.json")


def load_hotspots(config_dir: Path = CONFIG_DIR) -> dict[str, Any]:
    return load_json(config_dir / "hotspots.json")


def load_metrics_config(config_dir: Path = CONFIG_DIR) -> dict[str, Any]:
    return load_json(config_dir / "metrics.json")


class HeldOutRepository:
    """In-memory accessor for held-out test and robustness trajectories only."""

    def __init__(self, data_dir: Path = DATA_DIR) -> None:
        self.data_dir = data_dir
        self.manifest = load_json(data_dir / "runs_manifest.json")
        self.runs_by_id: dict[str, dict[str, Any]] = {
            r["run_id"]: r for r in self.manifest["runs"]
        }
        with np.load(data_dir / "heldout_runs.npz", allow_pickle=False) as ar:
            self._x = ar["x"]
            self._y = ar["y"]
            self._severity = ar["severity"]

    def get_run_meta(self, run_id: str) -> dict[str, Any]:
        if run_id not in self.runs_by_id:
            raise KeyError(f"Unknown run_id: {run_id}")
        return self.runs_by_id[run_id]

    def get_run_arrays(self, run_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        meta = self.get_run_meta(run_id)
        sl = slice(meta["offset"], meta["offset"] + meta["duration_s"])
        return self._x[sl], self._y[sl], self._severity[sl], meta

    def default_run_id(self) -> str:
        # Default to featured test Thermal run (engine_132) or first featured run
        ft = self.manifest.get("featured_test", {})
        if "1" in ft:
            return f"engine_{ft['1']}"
        return self.manifest["runs"][0]["run_id"]
