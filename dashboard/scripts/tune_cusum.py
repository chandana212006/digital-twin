"""Tune CUSUM threshold h on healthy VALIDATION runs only (<= 5 false starts/h), then freeze."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sarf_v3.core import HISTORY, SENSORS, TARGETS
from sarf_v3.features import forecast

MAIN_WORK = ROOT / "sarf_v3" / "work" / "main"
MODEL_PATH = ROOT / "models" / "v3" / "final" / "aero_twin.joblib"
OUT_PATH = ROOT / "dashboard" / "config" / "cusum.json"

# D3 specification:
# 15 s residual z for thermal channels (cht_c, egt_c, oil_temp_c)
# 1 s residual z for oil_press_psi and vibration_g
CHANNEL_HORIZON = {
    "cht_c": 15,
    "egt_c": 15,
    "oil_press_psi": 1,
    "oil_temp_c": 15,
    "vibration_g": 1,
}
K_VALUE = 0.5
TARGET_FALSE_STARTS_PER_HOUR = 5.0


def compute_channel_z(x: np.ndarray, reference: dict) -> dict[str, np.ndarray]:
    """Compute causal residual z-scores matching sarf_v3/features.py normalization."""
    preds = {1: forecast(x, reference, 1), 15: forecast(x, reference, 15)}
    z_out = {}
    for j, sensor_idx in enumerate(TARGETS):
        name = SENSORS[sensor_idx]
        h = CHANNEL_HORIZON[name]
        med, scale = reference[h]
        resid = x[:, sensor_idx] - preds[h][:, j]
        z_out[name] = (resid - med[j]) / scale[j]
    return z_out


def precompute_max_cusum_traces(z_runs: list[dict[str, np.ndarray]], k: float) -> list[np.ndarray]:
    """Compute per-step max(S+, S-) across the 5 monitored channels (independent of h)."""
    traces = []
    for z_map in z_runs:
        n = len(next(iter(z_map.values())))
        eligible_len = n - (HISTORY - 1)
        run_max = np.zeros(eligible_len, dtype=float)
        sp = {ch: 0.0 for ch in CHANNEL_HORIZON}
        sm = {ch: 0.0 for ch in CHANNEL_HORIZON}
        for idx, t in enumerate(range(HISTORY - 1, n)):
            step_max = 0.0
            for ch, z_arr in z_map.items():
                z = float(z_arr[t])
                if not np.isfinite(z):
                    sp[ch] = 0.0
                    sm[ch] = 0.0
                    continue
                sp[ch] = max(0.0, sp[ch] + z - k)
                sm[ch] = max(0.0, sm[ch] - z - k)
                if sp[ch] > step_max:
                    step_max = sp[ch]
                if sm[ch] > step_max:
                    step_max = sm[ch]
            run_max[idx] = step_max
        traces.append(run_max)
    return traces


def eval_cusum_traces(traces: list[np.ndarray], h: float) -> dict:
    total_normal_s = sum(len(tr) for tr in traces)
    total_false_starts = 0
    total_alarm_s = 0
    for tr in traces:
        active = tr > h
        total_alarm_s += int(active.sum())
        starts = active & np.r_[True, ~active[:-1]]
        total_false_starts += int(starts.sum())
    hours = total_normal_s / 3600.0
    return {
        "h": float(h),
        "false_starts": int(total_false_starts),
        "normal_hours": float(hours),
        "false_starts_per_hour": float(total_false_starts / max(hours, 1e-9)),
        "normal_alarm_fraction": float(total_alarm_s / max(total_normal_s, 1)),
    }


def main() -> None:
    manifest = pd.read_csv(MAIN_WORK / "split_manifest.csv")
    # STRICTLY healthy validation runs only
    val_healthy = manifest[(manifest["split"] == "validation") & (manifest["mission_class"] == 0)]
    assert len(val_healthy) > 0, "No healthy validation runs found"
    assert set(val_healthy["split"]) == {"validation"}
    assert set(val_healthy["mission_class"]) == {0}

    with np.load(MAIN_WORK / "telemetry.npz", allow_pickle=False) as ar:
        x_all = ar["x"]

    art = joblib.load(MODEL_PATH)
    reference = art["reference"]

    z_runs = []
    for r in val_healthy.itertuples():
        x_run = x_all[r.offset : r.offset + r.n]
        z_runs.append(compute_channel_z(x_run, reference))

    traces = precompute_max_cusum_traces(z_runs, K_VALUE)

    sweep = []
    chosen = None
    for h in np.round(np.arange(1.0, 500.5, 0.5), 2):
        res = eval_cusum_traces(traces, float(h))
        sweep.append(res)
        if chosen is None and res["false_starts_per_hour"] <= TARGET_FALSE_STARTS_PER_HOUR:
            chosen = res

    if chosen is None:
        chosen = min(sweep, key=lambda r: r["false_starts_per_hour"])

    payload = {
        "badge": "EXPERIMENTAL",
        "k": K_VALUE,
        "h": chosen["h"],
        "channels": CHANNEL_HORIZON,
        "warmup_samples": HISTORY - 1,
        "tuning_split": "validation_healthy_only",
        "validation_healthy_runs": int(len(val_healthy)),
        "validation_engine_ids": [int(x) for x in val_healthy["engine_id"].tolist()],
        "target_false_starts_per_hour": TARGET_FALSE_STARTS_PER_HOUR,
        "validation_achieved_false_starts_per_hour": chosen["false_starts_per_hour"],
        "validation_false_starts": chosen["false_starts"],
        "validation_normal_hours": chosen["normal_hours"],
        "validation_normal_alarm_fraction": chosen["normal_alarm_fraction"],
        "frozen": True,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"Frozen CUSUM config: k={K_VALUE}, h={chosen['h']} -> "
        f"{chosen['false_starts_per_hour']:.2f} false starts/h on {len(val_healthy)} healthy validation runs"
    )


if __name__ == "__main__":
    main()
