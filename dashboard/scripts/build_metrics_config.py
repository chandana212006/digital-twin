"""Build dashboard/config/metrics.json directly from reports/v3/metrics.json (Section 10)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "reports" / "v3" / "metrics.json"
DST = ROOT / "dashboard" / "config" / "metrics.json"


def main() -> None:
    raw = json.loads(SRC.read_text(encoding="utf-8"))
    total_fit = (
        sum(raw["fit_seconds"].values())
        + sum(raw["ablation_fit_seconds"].values())
        + raw["fusion_seconds"]
        + sum(sum(fold.values()) for fold in raw["oof_fit_seconds"])
    )
    out = {
        "label": "reported, synthetic",
        "badge": "V3 MODEL",
        "source_file": "reports/v3/metrics.json",
        "selected": raw["selected"],
        "headline": {
            "m5_test_macro_f1_pct": round(raw["test"]["M5"]["macro_f1"] * 100, 2),
            "m4_vs_m3_pp": round((raw["test"]["M4"]["macro_f1"] - raw["test"]["M3"]["macro_f1"]) * 100, 2),
            "m4_vs_m3_ci95_pp": [round(x * 100, 2) for x in raw["bootstrap"]["paired_M4_minus_M3_95"]],
            "m5_false_starts_per_hour": round(raw["test"]["M5"]["false_starts_per_hour"], 2),
            "m5_event_detection_pct": round(raw["test"]["M5"]["event_recall"] * 100, 2),
        },
        "configurations": raw["test"],
        "validation": raw["validation"],
        "bootstrap": raw["bootstrap"],
        "scenarios": raw["scenarios"],
        "forecast": raw["forecast"],
        "targets": [
            {"metric": "Macro F1", "target": ">= 85%", "observed": round(raw["test"]["M5"]["macro_f1"] * 100, 2), "unit": "%", "met": raw["test"]["M5"]["macro_f1"] >= 0.85},
            {"metric": "Balanced accuracy", "target": ">= 85%", "observed": round(raw["test"]["M5"]["balanced_accuracy"] * 100, 2), "unit": "%", "met": raw["test"]["M5"]["balanced_accuracy"] >= 0.85},
            {"metric": "Binary F1", "target": ">= 85%", "observed": round(raw["test"]["M5"]["binary_f1"] * 100, 2), "unit": "%", "met": raw["test"]["M5"]["binary_f1"] >= 0.85},
            {"metric": "Thermal recall", "target": ">= 80%", "observed": round(raw["test"]["M5"]["classes"]["Overheating / thermal degradation"]["recall"] * 100, 2), "unit": "%", "met": raw["test"]["M5"]["classes"]["Overheating / thermal degradation"]["recall"] >= 0.80},
            {"metric": "Lubrication recall", "target": ">= 80%", "observed": round(raw["test"]["M5"]["classes"]["Lubrication degradation"]["recall"] * 100, 2), "unit": "%", "met": raw["test"]["M5"]["classes"]["Lubrication degradation"]["recall"] >= 0.80},
            {"metric": "Vibration recall", "target": ">= 80%", "observed": round(raw["test"]["M5"]["classes"]["Misfire-related vibration anomaly"]["recall"] * 100, 2), "unit": "%", "met": raw["test"]["M5"]["classes"]["Misfire-related vibration anomaly"]["recall"] >= 0.80},
            {"metric": "False starts/h", "target": "<= 5", "observed": round(raw["test"]["M5"]["false_starts_per_hour"], 2), "unit": "/h", "met": raw["test"]["M5"]["false_starts_per_hour"] <= 5.0},
            {"metric": "Replay latency", "target": "<= 20 ms", "observed": round(raw["replay"]["end_to_end_ms_per_sample"], 2), "unit": "ms", "met": raw["replay"]["end_to_end_ms_per_sample"] <= 20.0},
        ],
        "dataset": {
            "total_runs": sum(raw["run_counts"].values()),
            "total_rows": raw["total_rows"],
            "test_eligible_rows": raw["test_eligible"],
            "run_counts": raw["run_counts"],
            "sample_counts": raw["sample_counts"],
        },
        "compute": {
            "fitting_s": round(total_fit, 1),
            "artifact_mb": round(raw["model_bytes"] / 1_000_000, 2),
            "replay_ms_per_sample": round(raw["replay"]["end_to_end_ms_per_sample"], 2),
            "replay_observations": raw["replay"]["rows"],
            "batch_ms_per_sample": round(raw["base_shared_batch_ms_per_sample"], 4),
        },
        "caveats": [
            "M1 and M2 were not evaluated with the M5 alarm policy, so M5 vs M1/M2 mixes model and policy effects.",
            "M4 (argmax) is 0.84 pp below M2 on test macro F1 (86.35% vs 87.19%).",
            "Scores are uncalibrated; synthetic single faults only; no sensor drift; ideal 1 Hz sampling; no field validation.",
            "Credit: fault equations derived from SIH-RavenClaw, MIT License, Copyright (c) 2026 SIH26054 Team.",
        ],
    }
    DST.parent.mkdir(parents=True, exist_ok=True)
    DST.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {DST}")


if __name__ == "__main__":
    main()
