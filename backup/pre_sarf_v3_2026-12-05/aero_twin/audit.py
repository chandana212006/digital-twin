"""Audit injector metadata and signal changes against verified CAFUC2 pairs."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .data import SENSORS, describe, intervals, load_flight, load_labels, quantize
from .evaluation import classify, operational
from .physics import HORIZONS, filled, forecasts


def metadata_checks(root, table, output):
    counts = {family: Counter() for family in ("throttle", "thermal_rise", "thermal_drop")}
    metadata = {}
    for path in root.glob("abnormal_data/*/**/*.csv"):
        if path.relative_to(root).parts[1] not in {"accelerrator_operation", "engine_power_loss"}:
            continue
        if path.name not in {"cleaned_anomaly_segments.csv", "cleaned_cht_drop_segments.csv",
                             "anomaly_segments_engine.csv"}:
            continue
        for row in pd.read_csv(path).to_dict("records"):
            if "Abnormal_File" in row:
                family, aircraft = "thermal_rise", row["Aircraft_Model"]
                name, original = row["Abnormal_File"], row["Normal_File"]
                start, end = int(row["Start_Idx"]), int(row["End_Idx"])
            else:
                family = "throttle" if path.name == "cleaned_anomaly_segments.csv" else "thermal_drop"
                aircraft = path.parent.name.removeprefix("clean_data_")
                name, original = str(row["file"]), row["original_file"]
                start, end = int(row["start_idx"]), int(row["end_idx"])
            key = family, aircraft, Path(name).stem.removeprefix("cleaned_")
            metadata.setdefault(key, []).append((Path(original).stem, start, end))
    for row in table[table.kind > 0].itertuples():
        aircraft, original = row.group.split("/")
        key = row.family, aircraft, Path(row.path).stem.removeprefix("cleaned_")
        total = counts[row.family]
        entries = metadata.get(key, [])
        total["variants"] += 1
        total["variants_with_metadata"] += bool(entries)
        if not entries:
            continue
        _, labels = load_flight(output, row.id)
        expected = np.zeros(len(labels), dtype=bool)
        for source, start, end in entries:
            total["metadata_segments"] += 1
            total["correct_source_segments"] += source == original
            if 0 <= start <= end < len(labels):
                expected[start:end+1] = True
            else:
                total["invalid_segment_bounds"] += 1
        total["labels_equal_metadata_inclusive"] += np.array_equal(expected, labels > 0)
        total["label_rows_outside_metadata"] += int(((labels > 0) & ~expected).sum())
        total["metadata_rows_outside_labels"] += int((expected & (labels == 0)).sum())
    return {k: dict(v) for k, v in counts.items()}


def injector_checks(output, table, metrics, audit):
    normals = table[table.kind == 0].set_index("group").id.to_dict()
    result = {}
    for name in ("throttle", "thermal_rise", "thermal_drop"):
        all_rows = table[table.family == name]
        channels = {sensor: {} for sensor in SENSORS}
        values = {sensor: [] for sensor in SENSORS}
        for record in all_rows.itertuples():
            raw, y = load_flight(output, record.id)
            normal, _ = load_flight(output, normals[record.group])
            diff = raw - normal
            for i, sensor in enumerate(SENSORS):
                active = (y > 0) & np.isfinite(diff[:, i]) & (np.abs(diff[:, i]) > 1e-7)
                values[sensor].append(diff[active, i])
        entries = [row for row in audit["injections"] if row["family"] == name]
        for sensor, summary in channels.items():
            a = [row["sensors"][sensor] for row in entries]
            for count in ("changed_active", "changed_outside", "missing_mismatch"):
                summary[count] = sum(v[count] for v in a)
            for percent in ("off_grid_active_pct", "paired_off_grid_pct"):
                summary[percent] = float(np.average([v[percent] for v in a], weights=[row["active_rows"] for row in entries]))
            summary["signed_delta_among_changed_rows"] = describe(np.concatenate(values[sensor]))
            for stat in ("boundary_step", "paired_boundary_step"):
                summary[f"{stat}_median_of_flight_p90"] = float(np.median([v[stat]["p90"] for v in a if v[stat]]))
        result[name] = channels

    coefficients = np.asarray(metrics["thermal"]["coefficients_a_b_c_d"])
    residual_stats = {}
    heldout = table[(table.split == "test") & (table.kind == 2)]
    for name, variants in heldout.groupby("family"):
        residual_stats[name] = {}
        anomalies = {h: [] for h in HORIZONS}
        controls = {h: [] for h in HORIZONS}
        for row in variants.itertuples():
            x, y = load_flight(output, row.id)
            normal, _ = load_flight(output, normals[row.group])
            affected = (np.abs(quantize(x)[:, 2:] - quantize(normal)[:, 2:]) > .05) & (y > 0)[:, None]
            x = filled(x)
            normal = filled(normal)
            for h in HORIZONS:
                actual = np.abs(x[:, 2:] - forecasts(x, coefficients, h))
                paired = np.abs(normal[:, 2:] - forecasts(normal, coefficients, h))
                keep = affected & np.isfinite(actual) & np.isfinite(paired)
                anomalies[h].append(actual[keep])
                controls[h].append(paired[keep])
        for h in HORIZONS:
            a, b = np.concatenate(anomalies[h]), np.concatenate(controls[h])
            residual_stats[name][str(h)] = {"n": len(a), "mean_abs_injected": float(a.mean()), "mean_abs_paired": float(b.mean()),
                                            "median_abs_injected": float(np.median(a)), "median_abs_paired": float(np.median(b))}
    return result, residual_stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("CAFUC2"))
    parser.add_argument("--output", type=Path, default=Path("aero_twin/run"))
    args = parser.parse_args()
    out = args.output
    reports = out / "reports"
    metrics = json.loads((reports / "metrics.json").read_text(encoding="utf-8"))
    audit = json.loads((reports / "dataset_audit.json").read_text(encoding="utf-8"))
    table = pd.read_csv(reports / "split_manifest.csv")
    meta = metadata_checks(args.data, table, out)
    injectors, residuals = injector_checks(out, table, metrics, audit)
    with np.load(out / "cache/test.npz", allow_pickle=False) as saved:
        y, flight, index = (saved[k] for k in ("y", "flight", "row"))
    test_table = table[table.split == "test"]
    lookup = test_table.set_index("id").group.to_dict()
    types = np.array([lookup[i].split("/")[0] if i in lookup else "" for i in range(flight.max()+1)])[flight]
    near_boundary = np.zeros(len(y), dtype=bool)
    for record in test_table.itertuples():
        truth = load_labels(out, record.id)
        edge = intervals(truth > 0).ravel()
        near = np.zeros(len(truth), dtype=bool)
        for second in edge:
            near[max(0, second-2):min(len(truth), second+2)] = True
        mask = flight == record.id
        near_boundary[mask] = near[index[mask]]
    selected = metrics["selected"]["file"]
    classifiers = {}
    subtype = {}
    boundary = {}
    for row in metrics["models"]:
        key = f"{row['name']} / {row['features']}"
        with np.load(out / "cache" / f"{Path(row['file']).stem}_predictions.npz", allow_pickle=False) as saved:
            prob = saved["p_test"]
        classifiers[key] = operational(out, test_table, flight, index, y, prob.argmax(axis=1) != 0)
        boundary[key] = classify(y[~near_boundary], prob[~near_boundary])["macro_f1"]
        if row["file"] == selected:
            aircraft = {kind: classify(y[types == kind], prob[types == kind]) for kind in sorted(set(types))}
            for family in ("thermal_drop", "thermal_rise"):
                keep = (y == 2) & np.isin(flight, test_table[test_table.family == family].id)
                subtype[family] = {"scored": int(keep.sum()), "recall": float((prob[keep].argmax(axis=1)==2).mean())}

    (reports / "supplement.json").write_text(json.dumps({"metadata": meta, "injectors": injectors,
        "residuals_by_horizon_and_family": residuals, "binary_operational_all_classifiers": classifiers,
        "test_by_aircraft": aircraft, "selected_thermal_recall_by_subtype": subtype,
        "macro_f1_outside_two_seconds_of_boundaries": boundary,
        "boundary_removed_by_class": np.bincount(y[near_boundary], minlength=3).tolist()}, indent=2), encoding="utf-8")
    lines = ["# CAFUC2 release audit and subgroup results", "",
             "## Pairing and metadata", "",
             "Pairing used unique row-aligned trajectory hashes. Metadata provided this independent check.", "",
             "| Family | Variants | Files with metadata | Source matches / segments | Files with exact label agreement |",
             "|---|---:|---:|---:|---:|"]
    for family, data in meta.items():
        lines.append(f"| {family} | {data['variants']} | {data['variants_with_metadata']} | "
                     f"{data.get('correct_source_segments',0)} / {data.get('metadata_segments',0)} | "
                     f"{data.get('labels_equal_metadata_inclusive',0)} |")
    throttle = meta["throttle"]
    drop = meta["thermal_drop"]
    lines.extend(["", f"Throttle row labels cover {throttle['label_rows_outside_metadata']:,} rows outside logged "
                       f"intervals. Only {throttle['metadata_rows_outside_labels']:,} metadata rows lack a row label. "
                       f"Thermal-drop row labels cover {drop['label_rows_outside_metadata']:,} additional rows. "
                       "Metadata confirms flight pairing. The main benchmark uses released row labels for event boundaries.", "",
                  "## Injection signatures", "",
                  "Raw sensor differences are calculated against the same rows of the verified normal flight. "
                  "The boundary statistic is the median across flights of the per-flight 90th percentile across label "
                  "onsets and offsets. Off-grid percentages use the benchmark's uniform input precision.", "",
                  "| Family | Sensor | Changed labelled / outside rows | Signed delta p10 / median / p90 | Boundary step injected / paired | Off-grid injected / paired |",
                  "|---|---|---:|---:|---:|---:|"])
    for family, channels in injectors.items():
        for sensor, row in channels.items():
            delta = row["signed_delta_among_changed_rows"]
            quantiles = "–" if delta is None else " / ".join(f"{delta[k]:g}" for k in ("p10","median","p90"))
            lines.append(f"| {family} | {sensor} | {row['changed_active']:,} / {row['changed_outside']:,} | {quantiles} | "
                         f"{row['boundary_step_median_of_flight_p90']:.2f} / {row['paired_boundary_step_median_of_flight_p90']:.2f} | "
                         f"{row['off_grid_active_pct']:.1f}% / {row['paired_off_grid_pct']:.1f}% |")
    lines.extend(["", "## Residual magnitude on modified cylinders", "",
                  "| Thermal family | Horizon (s) | Mean absolute residual injected / paired (°F) |",
                  "|---|---:|---:|"])
    for family, horizons in residuals.items():
        for h, row in horizons.items():
            lines.append(f"| {family} | {h} | {row['mean_abs_injected']:.3f} / {row['mean_abs_paired']:.3f} |")
    lines.extend(["", "Each horizon uses past measured controls and starts from one earlier CHT observation. "
                 "Longer horizons let errors accumulate under normal conditions too. Residual magnitudes alone "
                 "therefore give only a descriptive check for masking by frequent temperature corrections.", "",
                 "## Aircraft subgroups", "", "| Held-out aircraft type | Macro F1 |", "|---|---:|"])
    for kind, row in aircraft.items():
        lines.append(f"| {kind} | {row['macro_f1']:.4f} |")
    lines.extend(["", "Aircraft subgroups use the original grouped benchmark. All four aircraft types were represented "
                 "in training. The separate aircraft-held-out experiment uses different training groups.", "",
                 "## Binary results for all classifiers", "",
                 "| Classifier and features | F1 | False starts/h | Event recall | Median delay (s) | Missed |",
                 "|---|---:|---:|---:|---:|---:|"])
    for label, row in classifiers.items():
        lines.append(f"| {label} | {row['f1']:.4f} | {row['false_alarms_per_normal_hour']:.2f} | "
                     f"{row['event_detection_rate']:.2%} | {row['median_delay_s']} | {row['missed_events']} |")
    lines.extend(["", "## Boundary sensitivity", "",
                  "As a diagnostic, score the cached predictions after excluding two samples on either side of "
                  "each labelled onset or offset. This changes test prevalence and can remove entire brief throttle "
                  "events. It provides a descriptive check without tuning or retraining.", "",
                  f"Removed normal/throttle/thermal rows: {np.bincount(y[near_boundary], minlength=3).tolist()}.", "",
                  "| Model and features | Full test macro F1 | Macro F1 outside edge windows |",
                  "|---|---:|---:|"])
    for row in metrics["models"]:
        key = f"{row['name']} / {row['features']}"
        lines.append(f"| {key} | {row['test']['macro_f1']:.4f} | {boundary[key]:.4f} |")
    (reports / "release_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Release audit, subgroup metrics, and binary comparisons saved.")


if __name__ == "__main__":
    main()



