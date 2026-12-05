"""Export held-out test and robustness runs from sarf_v3/work/main into dashboard/data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MAIN_WORK = ROOT / "sarf_v3" / "work" / "main"
OUT_DIR = ROOT / "dashboard" / "data"
SENSORS = ("rpm", "map_inhg", "cht_c", "egt_c", "oil_press_psi", "oil_temp_c", "vibration_g", "ambient_c")
CLASS_LABELS = {
    0: "Normal",
    1: "Overheating / thermal degradation",
    2: "Lubrication degradation",
    3: "Misfire-related vibration anomaly",
}


def pick_representative(df: pd.DataFrame, cls: int) -> int:
    sub = df[df["mission_class"] == cls].copy()
    med = sub["n"].median()
    sub["distance"] = (sub["n"] - med).abs()
    chosen = sub.sort_values(["distance", "engine_id"]).iloc[0]
    return int(chosen["engine_id"])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(MAIN_WORK / "split_manifest.csv")
    with np.load(MAIN_WORK / "telemetry.npz", allow_pickle=False) as ar:
        x_all = ar["x"]
        y_all = ar["y"]
        sev_all = ar["severity"]

    # Training range bounds for D7 mission simulator out-of-range warnings
    train_rows = manifest[manifest["split"] == "train"]
    train_x = np.concatenate([x_all[r.offset : r.offset + r.n] for r in train_rows.itertuples()])
    training_ranges = {}
    for idx, name in enumerate(SENSORS):
        col = train_x[:, idx]
        training_ranges[name] = {
            "min": float(np.min(col)),
            "max": float(np.max(col)),
            "p01": float(np.percentile(col, 1)),
            "p99": float(np.percentile(col, 99)),
        }

    # Export ONLY held-out splits (test + robustness)
    heldout = manifest[manifest["split"].isin(["test", "robustness"])].copy()

    # Select featured demo runs per Section 7:
    # For each class on test set: closest to median duration, tie broken by engine ID.
    test_df = heldout[heldout["split"] == "test"]
    featured_test = {str(c): pick_representative(test_df, c) for c in range(4)}

    # Also include representative robustness runs (noise, weak, combined, nominal)
    rob_df = heldout[heldout["split"] == "robustness"]
    featured_robustness = {}
    for scen in ("noise", "weak", "combined", "nominal"):
        scen_df = rob_df[rob_df["scenario"] == scen]
        # Pick faulted run (class 1/2/3) closest to median duration for interesting demo, plus track all
        faulted = scen_df[scen_df["mission_class"] > 0]
        target_df = faulted if len(faulted) > 0 else scen_df
        med = target_df["n"].median()
        chosen = target_df.assign(distance=(target_df["n"] - med).abs()).sort_values(["distance", "engine_id"]).iloc[0]
        featured_robustness[scen] = int(chosen["engine_id"])

    x_chunks, y_chunks, sev_chunks = [], [], []
    runs_meta = []
    offset = 0
    for r in heldout.itertuples():
        sl = slice(r.offset, r.offset + r.n)
        x_run = x_all[sl].astype(np.float32)
        y_run = y_all[sl].astype(np.uint8)
        s_run = sev_all[sl].astype(np.float32)
        x_chunks.append(x_run)
        y_chunks.append(y_run)
        sev_chunks.append(s_run)

        eid = int(r.engine_id)
        is_feat_test = eid in featured_test.values()
        is_feat_rob = eid in featured_robustness.values()
        runs_meta.append({
            "run_id": f"engine_{eid}",
            "engine_id": eid,
            "split": str(r.split),
            "scenario": str(r.scenario),
            "mission_class": int(r.mission_class),
            "mission_label": CLASS_LABELS[int(r.mission_class)],
            "onset_s": int(r.onset_s),
            "duration_s": int(r.n),
            "severity": float(r.severity),
            "rate_exponent": float(r.rate_exponent),
            "ambient_initial_c": float(r.ambient_initial_c),
            "noise_factor": float(r.noise_factor),
            "offset": offset,
            "featured": bool(is_feat_test or is_feat_rob),
            "featured_role": (
                f"test_class_{r.mission_class}" if is_feat_test
                else (f"robustness_{r.scenario}" if is_feat_rob else None)
            ),
        })
        offset += int(r.n)

    np.savez_compressed(
        OUT_DIR / "heldout_runs.npz",
        x=np.concatenate(x_chunks),
        y=np.concatenate(y_chunks),
        severity=np.concatenate(sev_chunks),
    )

    manifest_out = {
        "source": "sarf_v3/work/main (held-out test + robustness splits only)",
        "data_notice": "All data is SYNTHETIC and output is ADVISORY ONLY.",
        "sensors": list(SENSORS),
        "training_ranges": training_ranges,
        "featured_test": featured_test,
        "featured_robustness": featured_robustness,
        "runs": runs_meta,
    }
    (OUT_DIR / "runs_manifest.json").write_text(json.dumps(manifest_out, indent=2), encoding="utf-8")
    print(f"Exported {len(runs_meta)} held-out runs ({offset:,} rows) to {OUT_DIR}")
    print("Featured test runs:", featured_test)
    print("Featured robustness runs:", featured_robustness)


if __name__ == "__main__":
    main()
