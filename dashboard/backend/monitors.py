"""Experimental and derived monitors: D3 CUSUM, D4 health indices, D6 time-to-limit, D7 simulator."""

from __future__ import annotations

from collections import deque
from typing import Any, Optional

import numpy as np
from scipy.stats import theilslopes

from sarf_v3.core import CLASSES, SENSORS, TARGETS
from sarf_v3.features import CONTROL, SCALE, THERMAL

LIMIT_CHANNEL_MAP = {
    "cht_c": ("cht_c_max", "max"),
    "egt_c": ("egt_c_max", "max"),
    "oil_press_psi": ("oil_press_psi_min", "min"),
    "oil_temp_c": ("oil_temp_c_max", "max"),
    "vibration_g": ("vibration_g_max", "max"),
}


class CusumMonitor:
    """D3 [EXPERIMENTAL]: Two-sided CUSUM on normalized residuals z."""

    def __init__(self, k: float, h: float, channels: dict[str, int]) -> None:
        self.k = float(k)
        self.h = float(h)
        self.channels = dict(channels)
        self.reset()

    def reset(self) -> None:
        self.s_plus = {ch: 0.0 for ch in self.channels}
        self.s_minus = {ch: 0.0 for ch in self.channels}
        self.alarm_starts = 0
        self._prev_alarm = False

    def update(
        self,
        z_1s: dict[str, Optional[float]],
        z_15s: dict[str, Optional[float]],
        warm_up: bool,
        unavailable: bool,
    ) -> dict[str, Any]:
        if unavailable:
            # Reset cumulative sums on missing telemetry gap
            for ch in self.channels:
                self.s_plus[ch] = 0.0
                self.s_minus[ch] = 0.0
            self._prev_alarm = False
            return {
                "badge": "EXPERIMENTAL",
                "k": self.k,
                "h": self.h,
                "alarm": None,
                "alarm_starts": self.alarm_starts,
                "channels": {
                    ch: {
                        "horizon_s": hz,
                        "z": None,
                        "s_plus": 0.0,
                        "s_minus": 0.0,
                        "alarm": None,
                    }
                    for ch, hz in self.channels.items()
                },
            }

        if warm_up:
            # Share exact 44-sample warm-up with M5 (no alarm decision during warm-up)
            channels_out = {}
            for ch, hz in self.channels.items():
                z_val = (z_15s if hz == 15 else z_1s).get(ch)
                channels_out[ch] = {
                    "horizon_s": hz,
                    "z": z_val,
                    "s_plus": 0.0,
                    "s_minus": 0.0,
                    "alarm": None,
                }
            return {
                "badge": "EXPERIMENTAL",
                "k": self.k,
                "h": self.h,
                "alarm": None,
                "alarm_starts": self.alarm_starts,
                "channels": channels_out,
            }

        any_alarm = False
        channels_out = {}
        for ch, hz in self.channels.items():
            z_val = (z_15s if hz == 15 else z_1s).get(ch)
            if z_val is None or not np.isfinite(z_val):
                self.s_plus[ch] = 0.0
                self.s_minus[ch] = 0.0
                channels_out[ch] = {
                    "horizon_s": hz,
                    "z": None,
                    "s_plus": 0.0,
                    "s_minus": 0.0,
                    "alarm": False,
                }
                continue
            zf = float(z_val)
            self.s_plus[ch] = max(0.0, self.s_plus[ch] + zf - self.k)
            self.s_minus[ch] = max(0.0, self.s_minus[ch] - zf - self.k)
            ch_alarm = bool(self.s_plus[ch] > self.h or self.s_minus[ch] > self.h)
            if ch_alarm:
                any_alarm = True
            channels_out[ch] = {
                "horizon_s": hz,
                "z": zf,
                "s_plus": self.s_plus[ch],
                "s_minus": self.s_minus[ch],
                "alarm": ch_alarm,
            }

        if any_alarm and not self._prev_alarm:
            self.alarm_starts += 1
        self._prev_alarm = any_alarm

        return {
            "badge": "EXPERIMENTAL",
            "k": self.k,
            "h": self.h,
            "alarm": any_alarm,
            "alarm_starts": self.alarm_starts,
            "channels": channels_out,
        }


class HealthMonitor:
    """D4 [DERIVED]: 100 * (1 - 15s moving average of class fused score)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._windows = {
            "thermal": deque(maxlen=15),
            "lubrication": deque(maxlen=15),
            "vibration": deque(maxlen=15),
        }

    def update(self, fused_scores: Optional[dict[str, Optional[float]]], unavailable: bool) -> Optional[dict[str, Optional[float]]]:
        if unavailable:
            self.reset()
            return None
        if fused_scores is None:
            return None

        t_score = fused_scores.get(CLASSES[1])
        l_score = fused_scores.get(CLASSES[2])
        v_score = fused_scores.get(CLASSES[3])
        if t_score is None or l_score is None or v_score is None:
            return None

        self._windows["thermal"].append(float(t_score))
        self._windows["lubrication"].append(float(l_score))
        self._windows["vibration"].append(float(v_score))

        thermal = 100.0 * (1.0 - float(np.mean(self._windows["thermal"])))
        lubrication = 100.0 * (1.0 - float(np.mean(self._windows["lubrication"])))
        vibration = 100.0 * (1.0 - float(np.mean(self._windows["vibration"])))
        overall = min(thermal, lubrication, vibration)
        return {
            "thermal": thermal,
            "lubrication": lubrication,
            "vibration": vibration,
            "overall": overall,
        }


def compute_time_to_limit(
    m5_class: Optional[int],
    history_60s: list[dict[str, Optional[float]]],
    limits: dict[str, Optional[float]],
) -> Optional[dict[str, Any]]:
    """D6 [EXPERIMENTAL]: Theil-Sen 60s trend to configured limits during M5 alarm only."""
    if m5_class is None or m5_class == 0:
        return None

    configured = {
        ch: (limit_key, direction, limits[limit_key])
        for ch, (limit_key, direction) in LIMIT_CHANNEL_MAP.items()
        if limits.get(limit_key) is not None
    }

    base_meta = {
        "badge": "EXPERIMENTAL",
        "label": "not validated remaining useful life",
        "note": "Throttle changes affect this estimate.",
        "active": True,
    }

    if not configured:
        return {
            **base_meta,
            "status": "limit_not_set",
            "message": "Limit not set",
            "channels": {},
        }

    channels_out: dict[str, Any] = {}
    for ch, (limit_key, direction, limit_val) in configured.items():
        pts = [
            (idx, row[ch])
            for idx, row in enumerate(history_60s)
            if row.get(ch) is not None and np.isfinite(row[ch])
        ]
        if len(pts) < 10:
            channels_out[ch] = {
                "limit_key": limit_key,
                "limit_value": float(limit_val),
                "direction": direction,
                "status": "no_clear_trend",
                "message": "No clear trend",
                "estimated_s": None,
                "range_s": None,
                "slope_per_s": None,
                "slope_ci90": None,
            }
            continue

        t_arr = np.array([p[0] for p in pts], dtype=float)
        y_arr = np.array([p[1] for p in pts], dtype=float)
        # scipy.stats.theilslopes: alpha is confidence level (0.90 = 90% CI)
        res = theilslopes(y_arr, t_arr, alpha=0.90)
        slope = float(res.slope)
        low_slope = float(res.low_slope)
        high_slope = float(res.high_slope)
        current_y = float(y_arr[-1])

        points_toward_limit = (
            (direction == "max" and low_slope > 0.0 and slope > 0.0)
            or (direction == "min" and high_slope < 0.0 and slope < 0.0)
        )

        if not points_toward_limit:
            channels_out[ch] = {
                "limit_key": limit_key,
                "limit_value": float(limit_val),
                "direction": direction,
                "status": "no_clear_trend",
                "message": "No clear trend",
                "estimated_s": None,
                "range_s": None,
                "slope_per_s": slope,
                "slope_ci90": [low_slope, high_slope],
            }
            continue

        delta = float(limit_val) - current_y
        if (direction == "max" and delta <= 0.0) or (direction == "min" and delta >= 0.0):
            est_s = 0.0
            range_s = [0.0, 0.0]
        else:
            est_s = float(delta / slope)
            b1 = float(delta / low_slope)
            b2 = float(delta / high_slope)
            range_s = [max(0.0, min(b1, b2)), max(0.0, max(b1, b2))]

        channels_out[ch] = {
            "limit_key": limit_key,
            "limit_value": float(limit_val),
            "direction": direction,
            "status": "estimated",
            "message": f"{est_s:.0f} s ({range_s[0]:.0f}–{range_s[1]:.0f} s)",
            "estimated_s": max(0.0, est_s),
            "range_s": range_s,
            "slope_per_s": slope,
            "slope_ci90": [low_slope, high_slope],
        }

    return {
        **base_meta,
        "status": "ok",
        "message": "Computed from last 60 s",
        "channels": channels_out,
    }


def simulate_mission(
    segments: list[dict[str, Any]],
    reference: dict[str, Any],
    training_ranges: dict[str, dict[str, float]],
    limits: dict[str, Optional[float]],
    initial_temp_c: Optional[float] = None,
) -> dict[str, Any]:
    """D7 [EXPERIMENTAL]: Forward roll-out of the frozen healthy grey-box reference."""
    warnings: list[dict[str, Any]] = []
    rpm_seq, map_seq, amb_seq = [], [], []
    for idx, seg in enumerate(segments):
        dur = int(seg["duration_s"])
        rpm_val = float(seg["rpm"])
        map_val = float(seg["map_inhg"])
        amb_val = float(seg["ambient_c"])
        for field, val in (("rpm", rpm_val), ("map_inhg", map_val), ("ambient_c", amb_val)):
            tr = training_ranges.get(field)
            if tr and (val < tr["min"] or val > tr["max"]):
                warnings.append({
                    "segment_index": idx,
                    "segment_name": seg.get("name", f"Segment {idx + 1}"),
                    "field": field,
                    "value": val,
                    "train_min": tr["min"],
                    "train_max": tr["max"],
                    "message": (
                        f"{seg.get('name', f'Segment {idx + 1}')}: {field}={val:.2f} "
                        f"outside training range [{tr['min']:.2f}, {tr['max']:.2f}]"
                    ),
                })
        rpm_seq.extend([rpm_val] * dur)
        map_seq.extend([map_val] * dur)
        amb_seq.extend([amb_val] * dur)

    n = len(rpm_seq)
    x = np.zeros((n, len(SENSORS)), dtype=float)
    x[:, 0] = rpm_seq
    x[:, 1] = map_seq
    x[:, 7] = amb_seq

    # Coefficients order matches TARGETS = (2, 3, 4, 5, 6)
    coeffs = reference["coefficients"]
    # Initial conditions at t = 0
    t0_temp = float(initial_temp_c) if initial_temp_c is not None else float(amb_seq[0] + 15.0)
    x[0, 2] = t0_temp  # cht_c
    x[0, 5] = t0_temp  # oil_temp_c

    # Initialize egt_c at steady-state equilibrium for segment 0 operating point
    egt_coef, egt_pole = coeffs[1]
    egt_controls = CONTROL[3]
    egt_drive0 = float(np.append(x[0, list(egt_controls)] / SCALE[list(egt_controls)], 1.0) @ egt_coef)
    x[0, 3] = egt_drive0 / max(1.0 - egt_pole, 1e-4)

    def eval_target(row_idx: int, j: int, target: int) -> float:
        coef, _ = coeffs[j]
        ctrls = CONTROL[target]
        vec = np.append(x[row_idx, list(ctrls)] / SCALE[list(ctrls)], 1.0)
        return float(vec @ coef)

    # Initial non-thermal targets (oil_press_psi, vibration_g) at t = 0
    x[0, 4] = eval_target(0, 2, 4)
    x[0, 6] = max(0.01, eval_target(0, 4, 6))

    for t in range(1, n):
        for j, target in enumerate(TARGETS):
            coef, pole = coeffs[j]
            drive = eval_target(t - 1, j, target)
            if target in THERMAL:
                x[t, target] = pole * x[t - 1, target] + drive
            else:
                val = drive
                if target == 6:
                    val = max(0.01, val)
                x[t, target] = val

    series: dict[str, list[Optional[float]]] = {
        "t": list(range(n)),
        "rpm": [float(v) for v in x[:, 0]],
        "map_inhg": [float(v) for v in x[:, 1]],
        "ambient_c": [float(v) for v in x[:, 7]],
    }
    margins: dict[str, Any] = {}
    for target in TARGETS:
        ch = SENSORS[target]
        vals = [float(v) for v in x[:, target]]
        series[ch] = vals
        limit_key, direction = LIMIT_CHANNEL_MAP[ch]
        lim = limits.get(limit_key)
        if lim is None:
            margins[ch] = {
                "limit_key": limit_key,
                "limit_value": None,
                "direction": direction,
                "status": "limit_not_set",
                "message": "Limit not set",
                "min_margin": None,
                "series": None,
            }
        else:
            if direction == "max":
                m_series = [float(lim - v) for v in vals]
            else:
                m_series = [float(v - lim) for v in vals]
            margins[ch] = {
                "limit_key": limit_key,
                "limit_value": float(lim),
                "direction": direction,
                "status": "ok",
                "message": f"Min margin {min(m_series):.2f}",
                "min_margin": float(min(m_series)),
                "series": m_series,
            }

    return {
        "badge": "EXPERIMENTAL",
        "notice": "Healthy engine only; long free-run forecasts are not validated.",
        "data_notice": "All data is SYNTHETIC and output is ADVISORY ONLY.",
        "duration_s": n,
        "warnings": warnings,
        "limits": limits,
        "limits_configured": any(v is not None for v in limits.values()),
        "series": series,
        "margins": margins,
    }
