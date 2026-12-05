"""Wrapper around frozen sarf_v3.inference.AeroTwin plus replay session state."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
from threadpoolctl import threadpool_limits

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sarf_v3.core import CLASSES, HISTORY, SENSORS, TARGETS
from sarf_v3.features import forecast
from sarf_v3.inference import AeroTwin

from .config_loader import (
    CONFIG_DIR,
    DATA_DIR,
    MODEL_DIR,
    HeldOutRepository,
    load_advisories,
    load_cusum_config,
    load_limits,
)
from .monitors import CusumMonitor, HealthMonitor, compute_time_to_limit

TARGET_NAMES = [SENSORS[i] for i in TARGETS]
STATUS_BY_CLASS = {
    0: "NORMAL",
    1: "THERMAL",
    2: "LUBRICATION",
    3: "VIBRATION",
}


class MockAeroTwin:
    """Explicit opt-in mock adapter (ONLY active when mock=True / SARF_MOCK=1)."""

    def __init__(self, reference: Optional[dict] = None) -> None:
        self.artifact = {
            "variant": "MOCK",
            "policy": {"thresholds": [0.77, 0.77, 0.84], "confirm": 3, "hold": 3},
            "reference": reference or {
                1: (np.zeros(5), np.ones(5)),
                15: (np.zeros(5), np.ones(5)),
            },
        }
        self.reset()

    def reset(self) -> None:
        self.history: list[np.ndarray] = []
        self.count = 0

    def update(self, readings: dict[str, Any]) -> dict[str, Any]:
        item = np.array([readings.get(s) for s in SENSORS], dtype=float)
        item[~np.isfinite(item)] = np.nan
        self.history.append(item)
        if len(self.history) > HISTORY:
            self.history.pop(0)
        self.count += 1
        has_nan = any(np.isnan(r).any() for r in self.history)
        valid = self.count >= HISTORY and not has_nan
        obs = {s: (float(v) if np.isfinite(v) else None) for s, v in zip(SENSORS, item)}
        pred = {n: obs[n] for n in TARGET_NAMES} if self.count >= 2 and not has_nan else {n: None for n in TARGET_NAMES}
        resid = {n: (0.0 if pred[n] is not None and obs[n] is not None else None) for n in TARGET_NAMES}
        fused = {c: (1.0 if i == 0 else 0.0) for i, c in enumerate(CLASSES)} if valid else None
        return {
            "observed": obs,
            "healthy_prediction": pred,
            "residuals": resid,
            "global_scores": fused,
            "thermal_score": 0.0 if valid else None,
            "lubrication_score": 0.0 if valid else None,
            "combustion_score": 0.0 if valid else None,
            "fused_scores": fused,
            "category": CLASSES[0] if valid else None,
            "class": 0 if valid else None,
            "alarm": False if valid else None,
            "warm_up": self.count < HISTORY,
            "data_quality": "ok" if valid else ("missing_history" if has_nan else "warm_up"),
            "probabilities_calibrated": False,
        }


class EngineTwinService:
    """Thread-safe service managing frozen V3 AeroTwin loading and per-session replay."""

    def __init__(
        self,
        model_dir: Path = MODEL_DIR,
        data_dir: Path = DATA_DIR,
        config_dir: Path = CONFIG_DIR,
        mock: Optional[bool] = None,
    ) -> None:
        self.model_dir = model_dir
        self.config_dir = config_dir
        self.mock_mode = bool(mock) if mock is not None else (os.getenv("SARF_MOCK", "0") == "1")
        self.repo = HeldOutRepository(data_dir)
        self.advisories = load_advisories(config_dir)
        self.cusum_cfg = load_cusum_config(config_dir)
        # Verify frozen V3 artifact loads cleanly unless explicit mock mode is set
        if self.mock_mode:
            self._shared_artifact = None
        else:
            with threadpool_limits(limits=2):
                probe = AeroTwin.load(model_dir)
                self._shared_artifact = probe.artifact

    def create_session(self) -> "ReplaySession":
        if self.mock_mode:
            twin = MockAeroTwin()
        else:
            twin = AeroTwin(self._shared_artifact)
        return ReplaySession(
            twin=twin,
            repo=self.repo,
            cusum_cfg=self.cusum_cfg,
            advisories=self.advisories,
            config_dir=self.config_dir,
            mock_mode=self.mock_mode,
        )


class ReplaySession:
    """Independent per-connection replay & state manager."""

    def __init__(
        self,
        twin: Any,
        repo: HeldOutRepository,
        cusum_cfg: dict[str, Any],
        advisories: dict[str, Any],
        config_dir: Path,
        mock_mode: bool = False,
    ) -> None:
        self.twin = twin
        self.repo = repo
        self.cusum_cfg = cusum_cfg
        self.advisories = advisories
        self.config_dir = config_dir
        self.mock_mode = mock_mode

        self.cusum = CusumMonitor(
            k=cusum_cfg["k"],
            h=cusum_cfg["h"],
            channels=cusum_cfg["channels"],
        )
        self.health = HealthMonitor()
        self.run_id: str = self.repo.default_run_id()
        self._x: np.ndarray = np.empty((0, len(SENSORS)))
        self._y: np.ndarray = np.empty(0)
        self._severity: np.ndarray = np.empty(0)
        self._meta: dict[str, Any] = {}
        self.t: int = -1
        self._obs_history_60s: list[dict[str, Optional[float]]] = []
        self._m4_alarm_starts: int = 0
        self._m5_alarm_starts: int = 0
        self._prev_m4_alarm: bool = False
        self._prev_m5_alarm: bool = False
        self.load_run(self.run_id)

    def load_run(self, run_id: str) -> dict[str, Any]:
        x, y, sev, meta = self.repo.get_run_arrays(run_id)
        self.run_id = run_id
        self._x = x
        self._y = y
        self._severity = sev
        self._meta = meta
        self.reset()
        return meta

    def reset(self) -> None:
        self.twin.reset()
        self.cusum.reset()
        self.health.reset()
        self.t = -1
        self._obs_history_60s = []
        self._m4_alarm_starts = 0
        self._m5_alarm_starts = 0
        self._prev_m4_alarm = False
        self._prev_m5_alarm = False

    @property
    def duration_s(self) -> int:
        return int(len(self._x))

    def has_next(self) -> bool:
        return self.t + 1 < len(self._x)

    def _compute_15s_and_z(
        self,
        observed: dict[str, Optional[float]],
        expected_1s: dict[str, Optional[float]],
        residual_1s: dict[str, Optional[float]],
    ) -> tuple[dict[str, Optional[float]], dict[str, Optional[float]], dict[str, Optional[float]], dict[str, Optional[float]]]:
        ref = self.twin.artifact["reference"]
        med1, scale1 = ref[1]
        med15, scale15 = ref[15]

        expected_15s: dict[str, Optional[float]] = {n: None for n in TARGET_NAMES}
        residual_15s: dict[str, Optional[float]] = {n: None for n in TARGET_NAMES}
        z_1s: dict[str, Optional[float]] = {n: None for n in TARGET_NAMES}
        z_15s: dict[str, Optional[float]] = {n: None for n in TARGET_NAMES}

        # 1s z-scores from 1s residuals
        for j, name in enumerate(TARGET_NAMES):
            r1 = residual_1s.get(name)
            if r1 is not None and np.isfinite(r1):
                z_1s[name] = float((r1 - med1[j]) / scale1[j])

        # 15s forecast for thermal targets (cht_c, egt_c, oil_temp_c)
        if not self.mock_mode and len(self.twin.history) > 15:
            hist_arr = np.array(self.twin.history, dtype=float)
            f15 = forecast(hist_arr, ref, 15)[-1]
            for j, name in enumerate(TARGET_NAMES):
                val = f15[j]
                obs_v = observed.get(name)
                if np.isfinite(val) and obs_v is not None and np.isfinite(obs_v):
                    expected_15s[name] = float(val)
                    r15 = float(obs_v - val)
                    residual_15s[name] = r15
                    z_15s[name] = float((r15 - med15[j]) / scale15[j])

        return expected_15s, residual_15s, z_1s, z_15s

    def process_reading(
        self,
        readings: dict[str, Any],
        step_index: int,
        truth: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Run one causal step. NEVER passes truth fields to AeroTwin."""
        # Strict input sanitization: ONLY the 8 SENSORS keys reach AeroTwin
        model_input = {s: readings.get(s) for s in SENSORS}

        with threadpool_limits(limits=2):
            t0 = time.perf_counter()
            res = self.twin.update(model_input)
            latency_ms = (time.perf_counter() - t0) * 1000.0

        dq = res["data_quality"]
        warm_up = bool(res["warm_up"])
        unavailable = dq == "missing_history"

        if unavailable:
            status = "UNAVAILABLE"
        elif warm_up or res["class"] is None:
            status = "WARMING_UP"
        else:
            status = STATUS_BY_CLASS[int(res["class"])]

        observed = res["observed"]
        expected_1s = res["healthy_prediction"]
        residual_1s = res["residuals"]
        expected_15s, residual_15s, z_1s, z_15s = self._compute_15s_and_z(
            observed, expected_1s, residual_1s
        )

        self._obs_history_60s.append(observed)
        if len(self._obs_history_60s) > 60:
            self._obs_history_60s.pop(0)

        fused_scores = res["fused_scores"]
        m5_class = res["class"]
        if fused_scores is not None:
            m4_class = int(np.argmax([fused_scores[c] for c in CLASSES]))
        else:
            m4_class = None

        m4_alarm = bool(m4_class is not None and m4_class > 0)
        m5_alarm = bool(m5_class is not None and m5_class > 0)
        if m4_alarm and not self._prev_m4_alarm:
            self._m4_alarm_starts += 1
        if m5_alarm and not self._prev_m5_alarm:
            self._m5_alarm_starts += 1
        if unavailable:
            self._prev_m4_alarm = False
            self._prev_m5_alarm = False
        else:
            self._prev_m4_alarm = m4_alarm
            self._prev_m5_alarm = m5_alarm

        cusum_out = self.cusum.update(z_1s, z_15s, warm_up=warm_up, unavailable=unavailable)
        health_out = self.health.update(fused_scores, unavailable=unavailable)
        limits = load_limits(self.config_dir)
        ttl_out = compute_time_to_limit(m5_class, self._obs_history_60s, limits)

        specialist_scores = (
            {
                "thermal": res["thermal_score"],
                "lubrication": res["lubrication_score"],
                "combustion": res["combustion_score"],
            }
            if res["thermal_score"] is not None
            else None
        )

        adv_states = self.advisories.get("states", {})
        adv_entry = adv_states.get(status, {})
        advisory_out = {
            "badge": "DERIVED",
            "attribution": self.advisories.get("attribution", "team guidance, not model output"),
            "status": status,
            "title": adv_entry.get("title", status),
            "severity": adv_entry.get("severity", "info"),
            "summary": adv_entry.get("summary", ""),
            "actions": adv_entry.get("actions", []),
        }

        return {
            "run_id": self.run_id,
            "t": int(step_index),
            "duration_s": self.duration_s,
            "status": status,
            "warm_up": warm_up,
            "data_quality": dq,
            "observed": observed,
            "expected_1s": expected_1s,
            "expected_15s": expected_15s,
            "residual": residual_1s,
            "residual_15s": residual_15s,
            "residual_z": z_1s,
            "residual_z_15s": z_15s,
            "global_scores": res["global_scores"],
            "specialist_scores": specialist_scores,
            "fused_scores": fused_scores,
            "m4_class": m4_class,
            "m5_class": m5_class,
            "m4_alarm_starts": self._m4_alarm_starts,
            "m5_alarm_starts": self._m5_alarm_starts,
            "cusum": cusum_out,
            "health": health_out,
            "time_to_limit": ttl_out,
            "advisory": advisory_out,
            "latency_ms": float(latency_ms),
            "probabilities_calibrated": False,
            "mock_mode": self.mock_mode,
            "truth": truth,
        }

    def step(self) -> Optional[dict[str, Any]]:
        if not self.has_next():
            return None
        self.t += 1
        row = self._x[self.t]
        readings = {s: float(row[i]) for i, s in enumerate(SENSORS)}
        truth = {
            "y": int(self._y[self.t]),
            "y_label": CLASSES[int(self._y[self.t])],
            "severity": float(self._severity[self.t]),
            "onset_s": int(self._meta["onset_s"]),
            "mission_class": int(self._meta["mission_class"]),
            "scenario": self._meta["scenario"],
            "engine_id": int(self._meta["engine_id"]),
        }
        return self.process_reading(readings, self.t, truth=truth)

    def seek(self, target_t: int) -> dict[str, Any]:
        """Reset all state and replay causally from row 0 up to target_t."""
        if len(self._x) == 0:
            raise ValueError("No run loaded")
        clamped = max(0, min(int(target_t), len(self._x) - 1))
        self.reset()
        out = None
        for _ in range(clamped + 1):
            out = self.step()
        assert out is not None
        return out
