"""Controlled perturbations of verified, held-out CAFUC2 pairs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import SEED, load_flight
from .evaluation import classify
from .physics import features, eligible
from .pipeline import AeroTwin


def run(output):
    table = pd.read_csv(output / "reports/split_manifest.csv")
    test = table[table.split == "test"].copy()
    test["aircraft"] = test.group.str.split("/").str[0]
    normals = test[test.kind == 0].copy()
    normals["distance"] = (normals.rows - normals.groupby("aircraft").rows.transform("median")).abs()
    selected = normals.sort_values(["distance", "group"]).drop_duplicates("aircraft")
    rows = test[test.group.isin(selected.group)]
    rng = np.random.default_rng(SEED)
    twin = AeroTwin.load(output / "models")
    y_all, predictions = [], {}
    total_rows = 0
    count_before_common = {}
    for record in rows.itertuples():
        x, y = load_flight(output, record.id)
        original, _ = load_flight(output, selected[selected.group == record.group].iloc[0].id)
        noise = x + rng.normal(size=x.shape) * np.array([20, .10, .5, .5, .5, .5])
        missing = x.copy()
        missing[rng.random(x.shape) < .01] = np.nan
        center = len(x) // 2
        missing[center:center+12, 2] = np.nan
        weaker = x.copy()
        weaker[y > 0] = original[y > 0] + .5*(x[y > 0] - original[y > 0])
        versions = {"Official matched subset": x, "Added noise": noise, "Missing sensors": missing,
                    "Half-strength labelled deviation": weaker}
        matrices = {name: features(raw, twin.coefficients)[0] for name, raw in versions.items()}
        masks = {name: eligible(mat) for name, mat in matrices.items()}
        for name, mask in masks.items():
            count_before_common[name] = count_before_common.get(name, 0) + int(mask.sum())
        common = np.logical_and.reduce(list(masks.values()))
        total_rows += len(x)
        y_all.append(y[common])
        for name, mat in matrices.items():
            predictions.setdefault(name, []).append(twin.classifier.predict_proba(mat[common, :twin.width]))
    truth = np.concatenate(y_all)
    report = {"selection": sorted(selected.group), "rows_total": total_rows, "rows_jointly_scored": len(truth),
              "eligible_before_intersection": count_before_common,
              "scenarios": {name: classify(truth, np.concatenate(prob)) for name, prob in predictions.items()}}
    reports = output / "reports"
    (reports / "robustness.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = ["# Synthetic stress checks", "", f"{len(selected)} source flights, one per aircraft, "
             f"selected by median normal flight length (ties by ID). All variants used. "
             f"{len(truth):,}/{total_rows:,} shared eligible samples. These are modified held-out experiments.", "",
             "| Scenario | Macro F1 | Eligible rows before common mask |", "|---|---:|---:|"]
    for name, m in report["scenarios"].items():
        lines.append(f"| {name} | {m['macro_f1']:.4f} | {count_before_common[name]:,} |")
    lines.extend(["", "Noise is independent Gaussian with SD 20 rpm, 0.10 US gal/h and 0.5 °F per cylinder. "
                  "Missingness removes 1% of values independently and adds a 12-second CHT1 outage per variant. "
                  "Half-strength uses 50% of each matched deviation within labelled rows, preserving original event times. "
                  "The matched subset is recomputed on the same eligible rows as all perturbations.", ""])
    (reports / "robustness.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Stress checks completed on {len(truth):,} common rows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("aero_twin/run"))
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.output)
