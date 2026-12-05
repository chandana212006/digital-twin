"""Render the cached benchmark as presentation tables and static figures."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import CLASSES, SENSORS, intervals, load_flight
from .physics import features, filled

COLORS = ["#17628a", "#d36a29", "#21866e"]


def generate(output, report, table):
    reports = output / "reports"
    figures = reports / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .18, "figure.dpi": 115})
    models = report["models"]
    winner = report["selected"]
    selected = winner["test"]
    configs = ["F1", "F2", "F3"]
    names = list(dict.fromkeys(row["name"] for row in models))
    shorthand = ["Logistic regression", "Random forest", "Histogram boosting"]

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(figures / f"{name}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    comparisons = []
    for row in models:
        result = row["test"]
        comparisons.append({"Model": row["name"], "Features": row["features"], "Accuracy": result["accuracy"],
                            "Macro F1": result["macro_f1"], "Balanced accuracy": result["balanced_accuracy"],
                            "Validation Macro F1": row["validation"]["macro_f1"],
                            "Training time (s)": row["train_s"], "Inference latency (us/sample, batch)": row["batch_us_per_sample"],
                            "Model bytes": row["model_bytes"], "Macro F1 CI low": result["macro_f1_ci95"][0],
                            "Macro F1 CI high": result["macro_f1_ci95"][1], "Converged": row["converged"]})
    pd.DataFrame(comparisons).to_csv(reports / "model_comparison.csv", index=False)
    grid = np.array([r["test"]["macro_f1"] for r in models]).reshape(3, 3)

    fig, ax = plt.subplots(figsize=(8, 4))
    for i, config in enumerate(configs):
        ax.bar(np.arange(3) + (i-1)*.23, grid[:, i], .22, label=config, color=COLORS[i])
    ax.set(xticks=np.arange(3), xticklabels=shorthand, ylabel="Held-out macro F1", ylim=(0, 1),
           title="Classifier comparison across feature sets")
    ax.legend()
    save(fig, "04_classifiers")

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, name in enumerate(shorthand):
        ax.plot(configs, grid[i], "o-", label=name, color=COLORS[i])
    ax.set(ylabel="Held-out macro F1", ylim=(0, 1), title="Ablation from raw signals to thermal residuals")
    ax.legend()
    save(fig, "05_ablation")

    fig, axes = plt.subplots(3, 3, figsize=(12, 10), sharex=True, sharey=True)
    for ax, row in zip(axes.flat, models, strict=True):
        cm = np.array(row["test"]["confusion"])
        frac = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(frac, vmin=0, vmax=1, cmap="Blues")
        ax.grid(False)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i,j]:,}\n{frac[i,j]:.1%}", ha="center", va="center",
                        color="white" if frac[i,j] > .55 else "#162b40", fontsize=8)
        ax.set(title=f"{shorthand[names.index(row['name'])]} · {row['features']}",
               xticks=range(3), yticks=range(3), xticklabels=["Normal", "Throttle", "Thermal"],
               yticklabels=["Normal", "Throttle", "Thermal"])
    fig.supxlabel("Predicted class")
    fig.supylabel("True class")
    save(fig, "06_confusion")

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, metric in enumerate(("precision", "recall", "f1")):
        ax.bar(np.arange(3) + (i-1)*.23, [selected["classes"][name][metric] for name in CLASSES],
               .22, color=COLORS[i], label=metric.upper())
    ax.set(xticks=np.arange(3), xticklabels=CLASSES, ylim=(0, 1), ylabel="Score",
           title=f"Class performance · {winner['features']} / {winner['name']}")
    ax.legend()
    save(fig, "07_per_class")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    labels = [short for short in shorthand for _ in configs]
    for ax, key, title in zip(axes, ("train_s", "batch_us_per_sample"), ("Training time (s)", "Batch inference (µs/sample)")):
        ax.barh(range(9), [r[key] for r in models], color=COLORS*3)
        ax.set(yticks=range(9), yticklabels=[f"{name} · {cfg}" for name, cfg in zip(labels, configs*3)],
               xlabel=title)
        ax.invert_yaxis()
    save(fig, "08_cost")

    heldout = table[(table.split == "test") & (table.family == "thermal_drop")]
    record = heldout.assign(distance=(heldout.rows - heldout.rows.median()).abs()).sort_values(["distance", "group"]).iloc[0]
    raw, truth = load_flight(output, record.id)
    _, forecasts, residual = features(raw, np.array(report["thermal"]["coefficients_a_b_c_d"]))
    x = filled(raw)
    events = intervals(truth > 0)
    start, end = next((s, e) for s, e in events if s >= 30)
    sl = slice(max(0, start - 65), min(len(truth), end + 85))
    sec = np.arange(len(truth))
    with np.load(output / "cache/test.npz", allow_pickle=False) as cache:
        sample = cache["flight"] == record.id
        row_idx = cache["row"][sample]
    with np.load(output / "cache/selected_scores.npz", allow_pickle=False) as cache:
        predicted = np.full(len(truth), np.nan)
        predicted[row_idx] = cache["prediction"][sample]
        response = np.full(len(truth), np.nan)
        response[row_idx] = cache["cusum"][sample]

    def axes_for(title, count=1):
        fig, axes = plt.subplots(count, 1, figsize=(9, 2.3*count + .8), sharex=True, squeeze=False)
        axes = axes[:, 0]
        for ax in axes:
            for s, e in events:
                if e >= sl.start and s <= sl.stop:
                    ax.axvspan(max(sl.start,s), min(sl.stop-1,e), color="#f2be8d", alpha=.35)
            ax.set_xlim(sl.start, sl.stop - 1)
        axes[-1].set_xlabel("Flight time (s, 1 Hz sample index)")
        fig.suptitle(title)
        return fig, axes

    fig, axes = axes_for("Measured and predicted cylinder temperatures", 4)
    for i, ax in enumerate(axes):
        ax.plot(sec[sl], x[sl, i+2], color="#172e42", label="Observed")
        ax.plot(sec[sl], forecasts[1][sl, i], color=COLORS[0], linestyle="--", label="1 s prediction")
        ax.plot(sec[sl], forecasts[30][sl, i], color=COLORS[2], alpha=.8, label="30 s prediction")
        ax.set_ylabel(f"CHT {i+1} (°F)")
    axes[0].legend(loc="best", ncol=3)
    save(fig, "01_cht_predictions")

    fig, axes = axes_for("Thermal residuals · shaded intervals are labelled thermal anomalies", 2)
    for i in range(4):
        axes[0].plot(sec[sl], residual[sl, i], label=f"CHT {i+1}")
        axes[1].plot(sec[sl], x[sl, i+2] - forecasts[30][sl, i])
    axes[0].legend(ncol=4)
    axes[0].set_ylabel("1 s residual (°F)")
    axes[1].set_ylabel("30 s residual (°F)")
    save(fig, "02_residuals")

    fig, axes = axes_for("Two-sided CUSUM response on the held-out thermal variant")
    h = report["baseline_comparison"]["CUSUM"]["h"]
    axes[0].plot(sec[sl], response[sl], color=COLORS[0], label="Maximum accumulated score")
    axes[0].axhline(h, color=COLORS[1], linestyle="--", label=f"Validation threshold H={h:g}")
    axes[0].set_ylabel("CUSUM score")
    axes[0].legend()
    save(fig, "03_cusum")

    fig, axes = axes_for(f"Held-out flight replay · {record.group}", 4)
    axes[0].plot(sec[sl], x[sl, 0], color=COLORS[0])
    axes[0].set_ylabel("Speed (rpm)")
    axes[1].plot(sec[sl], x[sl, 1], color=COLORS[2])
    axes[1].set_ylabel("Fuel flow (US gal/h)")
    axes[2].plot(sec[sl], x[sl, 2:])
    axes[2].set_ylabel("CHT 1–4 (°F)")
    axes[3].step(sec[sl], truth[sl], where="post", label="Label", color="#1d3343", linewidth=2.3)
    axes[3].step(sec[sl], predicted[sl], where="post", label="ML prediction", color=COLORS[1], linestyle="--")
    axes[3].set(yticks=range(3), yticklabels=["Normal", "Throttle", "Thermal"])
    axes[3].legend()
    save(fig, "09_heldout_replay")
    (reports / "representative_flight.json").write_text(json.dumps({
        "path": record.path, "group": record.group, "variant_id": int(record.id),
        "excerpt_seconds": [int(sl.start), int(sl.stop)], "rule": "Test thermal-drop variant nearest median flight length, tie by group. First event starting after warm-up."
    }, indent=2), encoding="utf-8")

    audit = json.loads((reports / "dataset_audit.json").read_text(encoding="utf-8"))
    counts = audit["source_groups"]
    run_kind = "Smoke run (engineering check only)" if report["smoke"] else "Main benchmark"
    result_lines = [
        "# AERO-TWIN benchmark", "", run_kind, "",
        f"**Selected on validation** · {winner['name']} / {winner['features']} "
        f"(macro F1 {winner['validation']['macro_f1']:.4f}). "
        f"Held-out macro F1 {selected['macro_f1']:.4f} (95% flight bootstrap CI "
        f"{selected['macro_f1_ci95'][0]:.4f} to {selected['macro_f1_ci95'][1]:.4f}).",
        "", "## Three-class test results", "",
        "| Classifier | Features | Val F1 | Test F1 | Accuracy | Balanced accuracy | Fit (s) | Batch (µs/row) |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in models:
        t = row["test"]
        result_lines.append(f"| {row['name']} | {row['features']} | {row['validation']['macro_f1']:.4f} | "
                            f"{t['macro_f1']:.4f} | {t['accuracy']:.4f} | {t['balanced_accuracy']:.4f} | "
                            f"{row['train_s']:.2f} | {row['batch_us_per_sample']:.2f} |")
    result_lines.extend(["", "## Does physics help?", "",
                         "| Classifier | F3 − F2 macro F1 | Paired 95% CI | Interpretation |",
                         "|---|---:|---:|---|"])
    for i, name in enumerate(names):
        lo, hi = report["f3_minus_f2_ci95"][name]
        outcome = "Improvement" if lo > 0 else ("Degradation" if hi < 0 else "Inconclusive")
        result_lines.append(f"| {name} | {grid[i,2] - grid[i,1]:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {outcome} |")
    result_lines.extend(["", "## Binary operational comparison", "",
                         "| Detector | Precision | Recall | F1 | False starts/h | Event recall | Median / p90 delay (s) | Missed |",
                         "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for name, b in report["baseline_comparison"].items():
        result_lines.append(f"| {name} | {b['precision']:.4f} | {b['recall']:.4f} | {b['f1']:.4f} | "
                            f"{b['false_alarms_per_normal_hour']:.2f} | {b['event_detection_rate']:.2%} | "
                            f"{b['median_delay_s']} / {b['p90_delay_s']} | {b['missed_events']} |")
    result_lines.extend(["", "## Forecasts on unmodified test flights", "",
                         "| Horizon (s) | Cylinder | Grey-box MAE/RMSE (°F) | Persistence MAE/RMSE (°F) | Grey-box R² |",
                         "|---:|---:|---:|---:|---:|"])
    for h, cylinders in report["thermal"]["thermal_test"].items():
        for c, m in cylinders.items():
            a, p = m["grey_box"], m["persistence"]
            result_lines.append(f"| {h} | {c} | {a['mae']:.3f} / {a['rmse']:.3f} | {p['mae']:.3f} / {p['rmse']:.3f} | {a['r2']:.4f} |")
    result_lines.extend(["", "## Provenance and injection audit", "",
                         f"{counts['train']} training, {counts['validation']} validation and {counts['test']} test source flights. "
                         "Each includes the baseline and three verified injected variants. "
                         "Counts per class before and after shared eligibility are in metrics.json.", "",
                         "| Variant | Flights | Label event count | Duration min / median / max (s) | Changed in labelled intervals |",
                         "|---|---:|---:|---:|---|"])
    for family in ("throttle", "thermal_rise", "thermal_drop"):
        subset = [row for row in audit["injections"] if row["family"] == family]
        duration = np.concatenate([row["durations"] for row in subset])
        sensors = [s for s in SENSORS if sum(row["sensors"][s]["changed_active"] for row in subset)]
        result_lines.append(f"| {family} | {len(subset)} | {len(duration)} | "
                            f"{duration.min()} / {np.median(duration):g} / {duration.max()} | {', '.join(sensors)} |")
    result_lines.extend(["", "Both rising and falling thermal injection families occur in the release. "
                         "Per-flight signed deltas, rounding-grid rates, paired boundary jumps, changed off-label values "
                         "and missingness mismatches are saved in dataset_audit.json. "
                         "Injector-specific jumps or noise may be predictive even after uniform rounding.", "",
                         f"Representative replay · {record.group}. The selection uses flight length and event order. "
                         "Raw faults are synthetic and score transfer to real engine faults is unverified.", ""])
    supplement_file = reports / "supplement.json"
    subtype = ""
    if supplement_file.exists():
        supplement = json.loads(supplement_file.read_text(encoding="utf-8"))
        recalls = supplement["selected_thermal_recall_by_subtype"]
        rise = recalls["thermal_rise"]["recall"]
        drop = recalls["thermal_drop"]["recall"]
        subtype = f"Thermal recall differed sharply by injection family, at **{rise:.1%}** for rises and **{drop:.1%}** for drops."
        result_lines.extend([subtype, "", "See [release audit](release_audit.md) for metadata disagreements, "
                             "matched sensor changes, residuals by class, and binary results for all nine classifiers.", ""])
    (reports / "results.md").write_text("\n".join(result_lines), encoding="utf-8")

    b = report["baseline_comparison"]
    winner_i = names.index(winner["name"])
    lo, hi = report["f3_minus_f2_ci95"][winner["name"]]
    summary = f"""# AERO-TWIN presentation brief

## Problem and evidence

Detect normal, throttle and thermal intervals using six channels from three physical parameter types.
RPM measures shaft speed, fuel flow approximates fuel input and four cylinder temperatures preserve localized heating.
CAFUC2 supplies real general-aviation baseline telemetry with synthetic interventions at 1 Hz. See the dataset citation
and release differences in [SOURCES.md](../../SOURCES.md).

## Method

The lumped balance C·dT/dt = Q_in − hA(T − T_ambient) motivates a stable first-order grey-box model.
The derivative is approximated by a·fuel + b·RPM − c·CHT + d. Four models fit normal training flights.
Causal one-, five- and thirty-second predictions generate residual features. The pipeline uses four grouped folds
for training residuals. Validation and test flights use the full normal-training fit.
Logistic regression provides a linear reference, random forest captures nonlinear interactions through bagging,
and histogram boosting tests sequentially fitted trees. Two-sided CUSUM supplies an independent binary
change detector. A direct deviation threshold tests whether large changes alone suffice.

## Results

- {winner['name']} / {winner['features']} won validation at **{winner['validation']['macro_f1']:.4f}** macro F1 and scored **{selected['macro_f1']:.4f}** on test.
- For the selected algorithm, F3 − F2 was **{grid[winner_i,2]-grid[winner_i,1]:+.4f}** test macro F1 (paired 95% CI {lo:+.4f} to {hi:+.4f}).
- Binary F1 was **{b['Selected ML']['f1']:.4f}** for selected ML, **{b['CUSUM']['f1']:.4f}** for CUSUM and **{b['Threshold']['f1']:.4f}** for the direct threshold. ML detected **{b['Selected ML']['event_detection_rate']:.1%}** of events with **{b['Selected ML']['false_alarms_per_normal_hour']:.1f}** false alarm starts per normal hour. The direct threshold detected **{b['Threshold']['event_detection_rate']:.1%}** with **{b['Threshold']['false_alarms_per_normal_hour']:.1f}** false starts per normal hour.
- Selected per-class F1 was **{selected['classes'][CLASSES[0]]['f1']:.3f}** normal, **{selected['classes'][CLASSES[1]]['f1']:.3f}** throttle, and **{selected['classes'][CLASSES[2]]['f1']:.3f}** thermal. {subtype}
- Selected fit took **{winner['train_s']:.2f} s**. Cached-feature batch inference took **{winner['batch_us_per_sample']:.2f} µs/sample** on this CPU.
- See [the full comparison and thermal forecasts](results.md), [all metrics](metrics.json) and [the nine figures](figures/).

## Limitations and future work

The held-out flights share aircraft types and synthetic injectors with training. Paired variants reuse normal
segments, so confidence intervals resample original flights. Labels describe injected intervals. Abrupt transitions,
rounding and injector noise can differ from real engine faults. The energy-balance coefficients absorb missing
load, ambient temperature and airflow and cannot identify physical constants independently. Probabilities are
uncalibrated. Real-fault telemetry, aircraft-held-out validation, timing metadata and probability calibration
would help assess transfer and deployment suitability.
"""
    replay_file = reports / "streaming_replay.json"
    if replay_file.exists():
        replay = json.loads(replay_file.read_text(encoding="utf-8"))
        summary += (f"\nThe held-out replay scored {replay['classified_rows']:,} of {replay['rows']:,} rows. "
                    f"Streaming and batch probabilities agreed to a maximum absolute difference of "
                    f"{replay['probability_max_absolute_error']:.1g}. Streaming averaged "
                    f"{replay['end_to_end_us_per_input_row']/1000:.2f} ms per input row, including CSV parsing.\n")
    robustness_file = reports / "robustness.json"
    if robustness_file.exists():
        stress = json.loads(robustness_file.read_text(encoding="utf-8"))["scenarios"]
        clean = stress["Official matched subset"]["macro_f1"]
        noisy = stress["Added noise"]["macro_f1"]
        summary += (f"\nIn the four-flight stress test, independent sensor noise reduced macro F1 "
                    f"from **{clean:.4f}** to **{noisy:.4f}** on matched rows. The benchmark gains depend "
                    "on the telemetry and injection characteristics.\n")
    extras = [("streaming_replay.json", "Verified streaming replay"), ("robustness.md", "Robustness checks"),
              ("aircraft_transfer.md", "Exploratory aircraft-held-out transfer"), ("release_audit.md", "Release audit")]
    links = [f"[{label}]({filename})" for filename, label in extras if (reports / filename).exists()]
    if links:
        summary += "\n" + " · ".join(links) + "\n"
    (reports / "presentation_summary.md").write_text(summary, encoding="utf-8")




