"""D8 [EXPERIMENTAL]: Compare M5, frozen CUSUM, and fixed-limit monitor on test runs."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dashboard"))

from sarf_v3.core import CLASSES, HISTORY, SENSORS, TARGETS
from sarf_v3.evaluation import evaluate
from sarf_v3.features import extract, forecast
from sarf_v3.inference import decisions, scores

from backend.config_loader import CONFIG_DIR, DATA_DIR, MODEL_DIR, load_cusum_config, load_limits
from backend.monitors import LIMIT_CHANNEL_MAP

MAIN_WORK = ROOT / "sarf_v3" / "work" / "main"
OUT_PATH = DATA_DIR / "monitor_comparison.json"


def eval_binary_monitor(
    alarm_preds: np.ndarray,
    data: dict[str, np.ndarray],
    test_table: pd.DataFrame,
) -> dict[str, Any]:
    """Compute detection delay, missed events, false starts/h with exact evaluation.py semantics."""
    y = data["y"]
    group = data["group"]
    second = data["second"]
    true = y > 0
    alarm = alarm_preds.astype(bool)

    normal_s = int((~true).sum())
    boundary = np.r_[True, np.diff(group) != 0]
    starts = alarm & (boundary | ~np.r_[False, alarm[:-1]])
    breaks = np.flatnonzero(np.r_[boundary, True])
    positions = {g: (i, j) for i, j, g in zip(breaks[:-1], breaks[1:], group[breaks[:-1]])}

    events = test_table[test_table["onset_s"] >= 0]
    delays = []
    for row in events.itertuples():
        i, j = positions[row.engine_id]
        eligible = second[i:j] >= row.onset_s
        hits = np.flatnonzero(alarm[i:j] & eligible)
        if len(hits):
            delays.append(int(second[i + hits[0]] - row.onset_s))

    false_starts = int((starts & ~true).sum())
    normal_hours = normal_s / 3600.0
    return {
        "events": int(len(events)),
        "detected_events": int(len(delays)),
        "missed_events": int(len(events) - len(delays)),
        "event_recall": float(len(delays) / max(1, len(events))),
        "median_delay_s": float(np.median(delays)) if delays else None,
        "p90_delay_s": float(np.percentile(delays, 90)) if delays else None,
        "false_starts": false_starts,
        "normal_hours": float(normal_hours),
        "false_starts_per_hour": float(false_starts / max(normal_hours, 1e-9)),
        "correct_subsystem_rate": None,  # Binary threshold monitors have no 4-class subsystem label
    }


def main() -> None:
    manifest = pd.read_csv(MAIN_WORK / "split_manifest.csv")
    test_table = manifest[manifest["split"] == "test"].copy()
    with np.load(MAIN_WORK / "telemetry.npz", allow_pickle=False) as ar:
        x_all = ar["x"]
        y_all = ar["y"]

    with threadpool_limits(limits=2):
        art = joblib.load(MODEL_DIR / "aero_twin.joblib")
    reference = art["reference"]
    cusum_cfg = load_cusum_config(CONFIG_DIR)
    limits = load_limits(CONFIG_DIR)

    # Build aligned eligible rows (t >= HISTORY - 1 = 44) across all 80 test runs
    x_chunks, fm_chunks, y_chunks, grp_chunks, sec_chunks = [], [], [], [], []
    cusum_alarms = []
    fixed_alarms = []

    ch_horizons = cusum_cfg["channels"]
    k_val = float(cusum_cfg["k"])
    h_val = float(cusum_cfg["h"])
    limits_configured = any(v is not None for v in limits.values())

    for row in test_table.itertuples():
        sl = slice(row.offset, row.offset + row.n)
        x_run = x_all[sl]
        y_run = y_all[sl]
        fm, _, _, expected = extract(x_run, reference)
        keep = np.arange(HISTORY - 1, len(x_run))
        x_chunks.append(x_run[keep])
        fm_chunks.append(fm[keep, : art["width"]])
        y_chunks.append(y_run[keep])
        grp_chunks.append(np.full(len(keep), row.engine_id))
        sec_chunks.append(keep)

        # CUSUM with identical 44-sample warm-up (starts updating at t = HISTORY - 1 = 44)
        z_by_ch = {}
        for j, target_idx in enumerate(TARGETS):
            name = SENSORS[target_idx]
            hz = int(ch_horizons[name])
            med, scale = reference[hz]
            resid = x_run[:, target_idx] - expected[hz][:, j]
            z_by_ch[name] = (resid - med[j]) / scale[j]

        sp = {ch: 0.0 for ch in ch_horizons}
        sm = {ch: 0.0 for ch in ch_horizons}
        run_cusum = np.zeros(len(keep), dtype=bool)
        for idx_k, t in enumerate(keep):
            active = False
            for ch in ch_horizons:
                zf = float(z_by_ch[ch][t])
                sp[ch] = max(0.0, sp[ch] + zf - k_val)
                sm[ch] = max(0.0, sm[ch] - zf - k_val)
                if sp[ch] > h_val or sm[ch] > h_val:
                    active = True
            run_cusum[idx_k] = active
        cusum_alarms.append(run_cusum)

        # Fixed-limit monitor (only if limits.yaml has values set)
        run_fixed = np.zeros(len(keep), dtype=bool)
        if limits_configured:
            for target_idx in TARGETS:
                ch = SENSORS[target_idx]
                lkey, direction = LIMIT_CHANNEL_MAP[ch]
                lval = limits.get(lkey)
                if lval is None:
                    continue
                vals = x_run[keep, target_idx]
                if direction == "max":
                    run_fixed |= vals > float(lval)
                else:
                    run_fixed |= vals < float(lval)
        fixed_alarms.append(run_fixed)

    data = {
        "x": np.concatenate(fm_chunks),
        "y": np.concatenate(y_chunks),
        "group": np.concatenate(grp_chunks),
        "second": np.concatenate(sec_chunks),
        "severity": np.zeros(sum(len(c) for c in y_chunks)),
    }

    with threadpool_limits(limits=2):
        prob, _ = scores(art["models"], data["x"], art["variant"])
    m5_pred = decisions(prob, data["group"], art["policy"])
    m5_eval = evaluate(m5_pred, prob, data, test_table, details=False)

    cusum_eval = eval_binary_monitor(np.concatenate(cusum_alarms), data, test_table)
    if limits_configured:
        fixed_eval = eval_binary_monitor(np.concatenate(fixed_alarms), data, test_table)
        fixed_status = "evaluated"
    else:
        fixed_eval = {
            "events": int((test_table["onset_s"] >= 0).sum()),
            "detected_events": None,
            "missed_events": None,
            "event_recall": None,
            "median_delay_s": None,
            "p90_delay_s": None,
            "false_starts": None,
            "normal_hours": m5_eval["normal_hours"],
            "false_starts_per_hour": None,
            "correct_subsystem_rate": None,
            "message": "Limit not set",
        }
        fixed_status = "limit_not_set"

    out = {
        "badge": "EXPERIMENTAL",
        "data_notice": "All data is SYNTHETIC and output is ADVISORY ONLY.",
        "split": "test",
        "test_runs": int(len(test_table)),
        "eligible_rows": int(len(data["y"])),
        "warmup_samples": int(HISTORY - 1),
        "cusum_config": {
            "k": k_val,
            "h": h_val,
            "tuning_split": cusum_cfg["tuning_split"],
        },
        "limits_configured": limits_configured,
        "monitors": {
            "M5": {
                "label": "M5 · SARF (alarm policy)",
                "badge": "V3 MODEL",
                "status": "evaluated",
                "events": m5_eval["events"],
                "detected_events": m5_eval["events"] - m5_eval["missed_events"],
                "missed_events": m5_eval["missed_events"],
                "event_recall": m5_eval["event_recall"],
                "median_delay_s": m5_eval["median_delay_s"],
                "p90_delay_s": m5_eval["p90_delay_s"],
                "false_starts_per_hour": m5_eval["false_starts_per_hour"],
                "correct_subsystem_rate": m5_eval["correct_category_event_recall"],
            },
            "CUSUM": {
                "label": f"CUSUM (k={k_val}, h={h_val})",
                "badge": "EXPERIMENTAL",
                "status": "evaluated",
                **cusum_eval,
            },
            "FIXED_LIMIT": {
                "label": "Fixed-Limit Monitor (config/limits.yaml)",
                "badge": "EXPERIMENTAL",
                "status": fixed_status,
                **fixed_eval,
            },
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved monitor comparison to {OUT_PATH}")
    print(json.dumps(out["monitors"], indent=2))


if __name__ == "__main__":
    main()
