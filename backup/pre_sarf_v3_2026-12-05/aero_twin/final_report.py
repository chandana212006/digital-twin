"""Render the V2 delivery alongside immutable V1 evidence."""

import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import CLASSES, load_labels
from .optimize import load, save

COLORS = ("#215f86", "#c3652b", "#257b63")


def generate(v1, v2, output, specimen, raw, replay, previous):
    reports = v2 / "reports"
    figure_dir = reports / "figures"
    figure_dir.mkdir(exist_ok=True)
    chosen = output["selected"]
    before = output["original_selected"]
    after = chosen["test"]
    replay_stats = output["replay"]
    v1_replay = load(v1 / "reports/streaming_replay.json")
    frontier = load(reports / "validation_selection.json")
    diagnostics = load(reports / "development_diagnostics.json")
    rows = output["comparisons"]
    final_stress = output["perturbations"]["models"]["final"]
    v1_stress = output["perturbations"]["models"]["v1"]
    plt.rcParams.update({"figure.dpi": 115, "axes.grid": True, "grid.alpha": .2,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})

    def save_figure(fig, filename):
        fig.tight_layout()
        fig.savefig(figure_dir / filename, dpi=170, bbox_inches="tight")
        plt.close(fig)

    def flat(row):
        t = row["test"]
        return {"version": row["stage"], "classifier": row["model"], "features": row["features"], "candidate": row["id"],
                "selected": row["stage"] == "V2" and row["id"] == chosen["id"],
                "validation_macro_f1": row["validation"].get("macro_f1"), "exploratory_test_macro_f1": t["macro_f1"],
                "accuracy": t["accuracy"], "balanced_accuracy": t["balanced_accuracy"],
                "binary_f1": t["binary"]["f1"], "binary_precision": t["binary"]["precision"],
                "binary_recall": t["binary"]["recall"], "event_recall": t["event_recall"],
                "normal_alarm_fraction": t["normal_alarm_fraction"], "false_alarms_per_normal_hour": t["false_alarms_per_normal_hour"],
                "throttle_recall": t["throttle_recall"], "thermal_rise_recall": t["thermal_rise_recall"],
                "thermal_drop_recall": t["thermal_drop_recall"], "median_delay_s": t["delay_median_s"],
                "p90_delay_s": t["delay_p90_s"], "fit_s": row["fit_s"],
                "batch_us_per_sample": row["batch_us"], "size_bytes": row["size_bytes"]}
    pd.DataFrame([flat(row) for row in rows]).to_csv(reports / "model_comparison.csv", index=False)

    by_name = {}
    for row in rows:
        if row["stage"] != "V2":
            continue
        if row["model"] not in by_name or row["validation"]["macro_f1"] > by_name[row["model"]]["validation"]["macro_f1"]:
            by_name[row["model"]] = row
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = list(by_name.values())
    y = np.arange(len(bars))
    ax.barh(y-.17, [r["validation"]["macro_f1"] for r in bars], .32, color=COLORS[0], label="Validation")
    ax.barh(y+.17, [r["test"]["macro_f1"] for r in bars], .32, color=COLORS[2], label="Exploratory test")
    ax.set(yticks=y, yticklabels=[f"{r['model']} ({r['features']})" for r in bars], xlim=(0,1),
           xlabel="Macro F1", title="Classifier comparison at validation-selected alarm settings")
    ax.invert_yaxis()
    ax.legend()
    save_figure(fig, "01_classifiers.png")

    original = [row for row in rows if row["stage"] == "V1"]
    fig, axes = plt.subplots(1,2, figsize=(10, 4.3))
    for i, model in enumerate(dict.fromkeys(r["model"] for r in original)):
        values = [r["test"]["macro_f1"] for r in original if r["model"] == model]
        axes[0].plot(["Raw", "+ Temporal", "+ Thermal"], values, "o-", label=model, color=COLORS[i])
    axes[0].set(ylim=(0,1), title="V1 initial held-out ablation", ylabel="Macro F1")
    axes[0].legend(fontsize=8)
    pair = [r for r in rows if r["stage"] == "V2" and r["id"] in ("weighted_rf_F3","weighted_rf_F4")]
    argmax = [next(r for r in frontier["policy_grid"] if r["id"] == m["id"] and r["policy"]["argmax"]) for m in pair]
    axes[1].bar(["F3","F4"], [r["macro_f1"] for r in argmax], color=COLORS[2])
    axes[1].set(ylim=(0,1), title="V2 matched forest · validation, argmax", ylabel="Macro F1")
    save_figure(fig, "02_physics_ablation.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    grid = frontier["policy_grid"]
    keep = [p for p in grid if p["false_alarms_per_normal_hour"] <= 160]
    ax.scatter([p["false_alarms_per_normal_hour"] for p in keep], [p["event_recall"]*100 for p in keep],
               s=12, color="#94a5af", alpha=.35, label="Candidate and policy")
    p = frontier["frontier"]
    if p:
        ax.scatter([r["false_alarms_per_normal_hour"] for r in p], [r["event_recall"]*100 for r in p],
                   color=COLORS[0], s=29, label="Eligible Pareto frontier")
    base, selected = output["validation_original"], chosen["validation"]
    for name, r, color in [("V1 forest",base,COLORS[1]),("Final",selected,COLORS[2])]:
        ax.scatter(r["false_alarms_per_normal_hour"], r["event_recall"]*100, marker="*", color=color,
                   s=155, label=name, zorder=4)
    ax.axhline(70, linestyle="--", color="#9f9d99", lw=1)
    ax.axvline(10, linestyle="--", color="#9f9d99", lw=1)
    ax.set(xlabel="False alarm starts per normal hour", ylabel="Detected events (%)",
           title="Validation trade-off under causal alarm policies")
    ax.legend()
    save_figure(fig, "03_false_alarms_events.png")

    fig, axes = plt.subplots(1, 2, figsize=(10,4))
    labels = ["Macro F1", "Binary F1", "Event recall", "Normal alarm time"]
    for i,r in enumerate((before,after)):
        axes[0].bar(np.arange(4)+(i-.5)*.32,
                    [r["macro_f1"],r["binary"]["f1"],r["event_recall"],r["normal_alarm_fraction"]],
                    .30,label=("V1","Final")[i],color=COLORS[i])
        axes[1].bar(i,r["false_alarms_per_normal_hour"],.55,color=COLORS[i])
    axes[0].set(xticks=np.arange(4), xticklabels=labels, ylim=(0,1), title="Scores and alarm occupancy")
    axes[0].tick_params(axis="x", labelrotation=18)
    axes[0].legend()
    axes[1].set(xticks=[0,1],xticklabels=["V1","Final"],ylabel="False starts / normal hour",title="Operational alarm rate")
    save_figure(fig, "04_original_vs_final.png")

    fig, ax = plt.subplots(figsize=(6,4.8))
    cm = np.array(after["confusion"])
    share = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i,j in np.ndindex(cm.shape):
        ax.text(j,i,f"{cm[i,j]:,}\n{share[i,j]:.1%}",ha="center",va="center",color="white" if share[i,j]>.55 else "#17242a")
    ax.set(xticks=range(3),yticks=range(3),xticklabels=["Normal","Throttle","Thermal"],
           yticklabels=["Normal","Throttle","Thermal"],xlabel="Predicted",ylabel="True",title="Final confusion matrix · exploratory test")
    ax.grid(False)
    save_figure(fig, "05_confusion.png")

    fig, ax = plt.subplots(figsize=(8,4))
    for i,r in enumerate((before, after)):
        ax.bar(np.arange(5)+(i-.5)*.33,[*r["recall"],r["thermal_rise_recall"],r["thermal_drop_recall"]],
               .31,label=("V1","Final")[i],color=COLORS[i])
    ax.set(xticks=range(5),xticklabels=["Normal","Throttle","Thermal","CHT rise","CHT drop"],ylim=(0,1),
           ylabel="Recall",title="Class and subtype recall · exploratory test")
    ax.legend()
    save_figure(fig, "06_per_class_recall.png")

    shutil.copyfile(v1 / "reports/figures/01_cht_predictions.png", figure_dir / "07_thermal_forecast.png")
    truth = load_labels(v1, specimen["variant_id"])
    v1_plot = np.full(len(raw), np.nan)
    final_plot = np.array([np.nan if row["class"] is None else row["class"] for row in replay])
    v1_plot[np.isfinite(final_plot)] = previous
    a,b = specimen["excerpt_seconds"]
    t = np.arange(a,b)
    fig, axes = plt.subplots(3,1,figsize=(10,6.4),sharex=True)
    axes[0].plot(t,raw[a:b,0],color=COLORS[0],label="RPM")
    fuel = axes[0].twinx()
    fuel.plot(t,raw[a:b,1],color=COLORS[2],label="Fuel")
    axes[0].set_ylabel("Speed (rpm)")
    fuel.set_ylabel("Fuel (US gal/h)",color=COLORS[2])
    axes[1].plot(t,raw[a:b,2:])
    axes[1].set_ylabel("CHT 1–4 (°F)")
    axes[2].step(t,truth[a:b],where="post",color="#192c38",label="Label",lw=2.0)
    axes[2].step(t,v1_plot[a:b],where="post",color=COLORS[1],label="V1",linestyle="--")
    axes[2].step(t,final_plot[a:b],where="post",color=COLORS[2],label="Final",linestyle=":")
    axes[2].set(yticks=range(3),yticklabels=["Normal","Throttle","Thermal"],xlabel="Flight time (s)")
    axes[2].legend(ncol=3,loc="best")
    axes[0].set_title(f"Representative replay · {specimen['group']}")
    save_figure(fig,"08_representative_replay.png")

    feature_map = {"measurement_units": {"E1 RPM": "rpm", "E1 FFlow": "US gal/h", "E1 CHT1–4": "°F"},
                   "grey_box": {"input": ["previous RPM", "previous fuel flow", "previous CHT per cylinder"],
                                "forecast_horizons_s": [1,5,30], "derived": "Measured CHT minus forecast"},
                   "final_classifier_input_order": output["final_model_input_names"],
                   "permutation": "Unchanged controls define within-flight operating quartiles. Intact 60s blocks are permuted, and all derived features are rebuilt. All four CHT channels move together.",
                   "importance_macro_f1_decrease": {k.removeprefix("permute_"): final_stress["clean"]["scores"]["macro_f1"]-v["scores"]["macro_f1"]
                                                   for k,v in final_stress.items() if k.startswith("permute_")}}
    save(reports / "feature_mapping.json", feature_map)
    fp_delta = before["false_alarms_per_normal_hour"]-after["false_alarms_per_normal_hour"]
    fp_pct = 100*fp_delta/before["false_alarms_per_normal_hour"]
    targets = [
        ("Macro F1",after["macro_f1"],.70,">="),
        ("Binary F1",after["binary"]["f1"],.50,">="),
        ("False starts/h",after["false_alarms_per_normal_hour"],10,"<="),
        ("Event recall",after["event_recall"],.70,">="),
        ("Thermal drop recall",after["thermal_drop_recall"],.60,">="),
        ("End-to-end ms/sample",replay_stats["end_to_end_ms_per_sample"],10,"<="),
    ]
    stage_a = frontier["stage_a_best"]
    report_lines = ["# AERO-TWIN V2 results", "",
        f"**Final · {chosen['model']} / {chosen['features']}**. Selected on {output['source_groups']['validation']} original source-flight groups.",
        f"Validation macro F1 {chosen['validation']['macro_f1']:.4f}, false starts/h {chosen['validation']['false_alarms_per_normal_hour']:.2f}, event recall {chosen['validation']['event_recall']:.1%}.",
        f"Threshold tuning alone selected {stage_a['id']} at validation F1 {stage_a['macro_f1']:.4f}. "
        f"{output['training_fit_count']} additional classifier fits. {output['xgboost']}", "",
        "## Original benchmark and exploratory reuse", "",
        "V1 retains the nine original held-out comparisons and the established F3 benefit. "
        f"V2 froze its selection before evaluating the same {output['test_eligible_rows']:,} test rows. Those results are exploratory.",
        "", "| Measure | V1 forest / F3 | Final |", "|---|---:|---:|"]
    for name, a, b in [
        ("Macro F1",before["macro_f1"],after["macro_f1"]),("Accuracy",before["accuracy"],after["accuracy"]),
        ("Balanced accuracy",before["balanced_accuracy"],after["balanced_accuracy"]),("Binary F1",before["binary"]["f1"],after["binary"]["f1"]),
        ("Binary precision",before["binary"]["precision"],after["binary"]["precision"]),("Binary recall",before["binary"]["recall"],after["binary"]["recall"]),
        ("Normal alarm fraction",before["normal_alarm_fraction"],after["normal_alarm_fraction"]),
        ("Event recall",before["event_recall"],after["event_recall"]),("Normal recall",before["recall"][0],after["recall"][0]),
        ("Throttle recall",before["throttle_recall"],after["throttle_recall"]),("Thermal recall",before["recall"][2],after["recall"][2]),
        ("Thermal rise recall",before["thermal_rise_recall"],after["thermal_rise_recall"]),
        ("Thermal drop recall",before["thermal_drop_recall"],after["thermal_drop_recall"]),
        ("False alarm starts/h",before["false_alarms_per_normal_hour"],after["false_alarms_per_normal_hour"]),
        ("End-to-end replay latency (ms/sample)",v1_replay["end_to_end_us_per_input_row"]/1000,replay_stats["end_to_end_ms_per_sample"]),
        ("Detected-event median delay (s)",before["delay_median_s"],after["delay_median_s"]),
        ("Detected-event p90 delay (s)",before["delay_p90_s"],after["delay_p90_s"])]:
        report_lines.append(f"| {name} | {a:.4f} | {b:.4f} |")
    report_lines.extend(["",f"False starts fell by **{fp_delta:.2f}/h ({fp_pct:.1f}%)**. "
                         f"Final detected {after['detected_events']:,}/{after['total_events']:,} events. Full backend replay verified "
                         f"{replay_stats['classified_rows']:,}/{replay_stats['rows']:,} rows with batch parity in {replay_stats['end_to_end_ms_per_sample']:.2f} ms/sample.",
                         f"The selected estimator used {chosen['fit_s']:.2f} s to fit and {chosen['batch_us']:.2f} µs/sample in batch probability inference. "
                         f"The final package artifact is {chosen['final_artifact_bytes']/1e6:.2f} MB.", "",
                         "## Validation decision and equal-budget comparison", "",
                         f"Eligibility retained at least {output['selection_constraints']['event_floor']:.1%} event recall and "
                         f"{output['selection_constraints']['throttle_floor']:.1%} throttle point recall, with normal alarm occupancy no higher than V1. "
                         f"The Pareto selection prioritized the {output['selection_constraints']['false_ceiling']:.2f}/h false alarm budget where attainable. "
                         "The remaining trade-off used macro F1, binary F1, event recall and thermal drop recall. "
                         "Throttle activation is immediate for threshold policies. Finite release hysteresis is at most two seconds following the last qualifying trigger.",
                         "", "| Candidate | Best event recall under shared FA budget | Lowest FA/h at final event recall ±3 points |",
                         "|---|---:|---:|"])
    for row in by_name.values():
        p = [r for r in frontier["policy_grid"] if r["id"] == row["id"]]
        under = [r for r in p if r["false_alarms_per_normal_hour"] <= output["selection_constraints"]["false_ceiling"]]
        similar = [r for r in p if abs(r["event_recall"]-chosen["validation"]["event_recall"]) <= .03]
        low = f"{min(r['false_alarms_per_normal_hour'] for r in similar):.2f}" if similar else "—"
        rate = f"{max(r['event_recall'] for r in under):.1%}" if under else "—"
        report_lines.append(f"| {row['model']} / {row['features']} | {rate} | {low} |")
    viable_at_target = [r for r in frontier["policy_grid"] if r["false_alarms_per_normal_hour"] <= 10
                        and r["normal_alarm_fraction"] <= base["normal_alarm_fraction"]
                        and r["throttle_recall"] >= output["selection_constraints"]["throttle_floor"]]
    if viable_at_target:
        best_at_target = max(viable_at_target, key=lambda r: r["event_recall"])
        report_lines.extend(["", f"At the 10/h aspirational budget with the same occupancy and throttle constraints, "
                             f"the best tested validation event recall was {best_at_target['event_recall']:.1%}. "
                             f"The selected policy maintained {selected['event_recall']:.1%} at a higher alarm rate."])
    report_lines.extend(["", "## Diagnostic findings", "",
                         f"Normal prevalence was {diagnostics['eligible_train_prior'][0]:.2%} on eligible training rows and "
                         f"{diagnostics['sampled_train_prior'][0]:.2%} after V1 sampling. Validation V1 median thermal scores were "
                         f"{diagnostics['distributions']['thermal_rise']['probability']['Thermal anomaly']['median']:.3f} for rises, "
                         f"{diagnostics['distributions']['thermal_drop']['probability']['Thermal anomaly']['median']:.3f} for drops, "
                         f"and {diagnostics['distributions']['normal']['probability']['Thermal anomaly']['median']:.3f} in normal rows. "
                         "Prior adjustment and per-family false starts are recorded in [development diagnostics](development_diagnostics.json). "
                         "Similar false-start counts across normal intervals in all four variant families point to score overlap across routine operation.",
                         "", "Short forecasts restart from recent CHT. The V1 matched residual audit found mean absolute errors "
                         "of 0.186 °F injected versus 0.154 °F paired at 1 s for falling thermal events. At 30 s these were 5.006 °F "
                         "versus 4.475 °F. Longer horizons increase the absolute deviation and the normal background. "
                         "Artificial boundary steps, temperature rounding and injected noise can influence detection.", "",
                         "## Separate validation perturbations", "",
                         "| Perturbation | V1 macro F1 | Final macro F1 |", "|---|---:|---:|"])
    for k in ("clean", "lower_noise", "V1_noise"):
        report_lines.append(f"| {k} | {v1_stress[k]['scores']['macro_f1']:.4f} | {final_stress[k]['scores']['macro_f1']:.4f} |")
    report_lines.extend(["", "The V1 noise standard deviations were 20 rpm, 0.10 US gal/h and 0.5 °F. Native normal absolute 1-s changes "
                         "had medians of 3 rpm, 0.03 US gal/h and 0.1 °F. This is a severe RMS white-noise stressor relative to CAFUC2 dynamics, "
                         "with independent Gaussian samples every second. The lower stress uses 2 rpm, 0.02 US gal/h and 0.1 °F. "
                         "Manufacturer documentation supports the parameter units. CAFUC2 lacks installed-sensor error spectra to establish field realism.", "",
                         "## Grouped feature importance", "",
                         "| Perturbed input block | Final validation macro F1 decrease |", "|---|---:|"])
    for name, change in feature_map["importance_macro_f1_decrease"].items():
        report_lines.append(f"| {name.replace('_',' ')} | {change:+.4f} |")
    report_lines.extend(["", "Results come from four representative validation source groups and shared rows. "
                         "Rolling features and thermal forecasts were recomputed after permuting raw signals. "
                         "Conditional blocked perturbations retain within-block timing and some operating dependence. They can still disrupt physical relationships at boundaries. "
                         "Importance describes this model's sensitivity, with no causal interpretation.", "",
                         "## Engineering targets", "", "| Measure | Target | Observed | Met |","|---|---:|---:|---|"])
    for name, value, goal, op in targets:
        met = value>=goal if op==">=" else value<=goal
        report_lines.append(f"| {name} | {op} {goal:g} | {value:.4f} | {'Yes' if met else 'No'} |")
    report_lines.extend(["", "## Confidence and limits", "",
                         "| Exploratory test metric | Paired 95% interval for final minus V1 |", "|---|---:|"])
    for name, ci in output["paired_flight_bootstrap_95"]["reused_test_exploratory"].items():
        report_lines.append(f"| {name.replace('_',' ')} | [{ci['delta'][0]:+.4f}, {ci['delta'][1]:+.4f}] |")
    report_lines.extend(["", "The 1,000 paired bootstrap draws resample original source flights with all variants together. "
                         "Validation intervals describe the selected policy on its selection partition. The reused test set has prior exposure. "
                         "Grouped cross-validation was omitted to keep the fit budget bounded. No independent follow-up data were added.", "",
                         "CAFUC2 is real baseline telemetry with synthetic faults. Real-engine fault performance, hardware noise behavior "
                         "and aircraft deployment readiness remain unverified.", ""])
    (reports / "results.md").write_text("\n".join(report_lines),encoding="utf-8")
    presentation = [
        "# AERO-TWIN V2 presentation brief", "",
        f"**Selected · {chosen['model']} / {chosen['features']}** at validation macro F1 {chosen['validation']['macro_f1']:.4f}. "
        "The original 120 source flights and fitted grey-box model were reused. Selection used validation alone.",
        "",
        f"- Macro F1 **{before['macro_f1']:.4f} → {after['macro_f1']:.4f}**, binary F1 **{before['binary']['f1']:.4f} → {after['binary']['f1']:.4f}**.",
        f"- False starts **{before['false_alarms_per_normal_hour']:.2f} → {after['false_alarms_per_normal_hour']:.2f}/h** ({fp_pct:.1f}% reduction), event recall **{before['event_recall']:.1%} → {after['event_recall']:.1%}**.",
        f"- Final sample recall **{after['recall'][0]:.1%} normal**, **{after['recall'][1]:.1%} throttle**, **{after['recall'][2]:.1%} thermal** "
        f"({after['thermal_rise_recall']:.1%} rise, {after['thermal_drop_recall']:.1%} drop).",
        f"- Replay **{replay_stats['end_to_end_ms_per_sample']:.2f} ms/sample** over **{replay_stats['rows']:,}** rows with exact class parity.",
        "- RPM and fuel flow measure mechanical operating changes and drive the grey-box prediction. Four CHT channels retain cylinder-local behavior. V1 residuals improved all three classifiers and forecasts exceeded persistence.",
        f"- Under the severe synthetic noise stress, V2 validation macro F1 was **{final_stress['V1_noise']['scores']['macro_f1']:.4f}** on the matched subset. Reused-test results are exploratory. Real fault and field noise performance remain unverified.",
        "", "[Full results](results.md) · [Comparison table](model_comparison.csv) · [Metrics](metrics.json) · [Figures](figures/)",
    ]
    (reports / "presentation_summary.md").write_text("\n".join(presentation)+"\n", encoding="utf-8")

    card = [
        "# AERO-TWIN V2 model card", "",
        f"**Model** · {chosen['model']} with {chosen['features']} and a validation-selected alarm policy.",
        f"**Artifact** · [Final package](v2/models/final), {chosen['final_artifact_bytes']/1e6:.2f} MB model, Python 3.12.", "",
        "## Intended use", "",
        "Research and demonstration with CAFUC2-like telemetry at 1 Hz. Outputs normal, throttle anomaly or thermal anomaly. "
        "Use one stateful instance per flight. The package runs offline without training telemetry. "
        "Field operation, safety-critical decisions and aircraft deployment have no validation in this study.", "",
        "## Inputs and outputs", "",
        "RPM in rpm, fuel flow in US gal/h and four CHT channels in °F. The grey-box model uses earlier "
        "RPM, fuel flow and CHT to predict cylinder temperature. Classifiers operate on the ordered features "
        "in [model metadata](v2/models/final/metadata.json). Thresholds and alarm settings are versioned with the model. "
        "Returned probabilities are uncalibrated. Use the policy-adjusted anomaly flag for the alert state.", "",
        "## Evaluation and known failure modes", "",
        f"- Validation macro F1 {chosen['validation']['macro_f1']:.4f} on 16 source-flight groups. "
        f"Exploratory macro F1 {after['macro_f1']:.4f} on 20 previously viewed test groups (627,540 shared eligible rows).",
        f"- Binary F1 {after['binary']['f1']:.4f}, {after['false_alarms_per_normal_hour']:.2f} false starts per normal hour, "
        f"{after['event_recall']:.1%} event recall and {after['normal_alarm_fraction']:.2%} of normal time under alarm.",
        f"- Recall by anomaly family was {after['throttle_recall']:.1%} throttle, {after['thermal_rise_recall']:.1%} CHT rise "
        f"and {after['thermal_drop_recall']:.1%} CHT drop. High false alarms, missed events and injection-family differences limit applicability.",
        f"- In matched validation stress checks, macro F1 moved from {final_stress['clean']['scores']['macro_f1']:.4f} clean to "
        f"{final_stress['lower_noise']['scores']['macro_f1']:.4f} with lower noise and {final_stress['V1_noise']['scores']['macro_f1']:.4f} with V1 noise. "
        "The noise levels are synthetic scenarios and sensor hardware accuracy is unverified.",
        f"- Replay latency was {replay_stats['end_to_end_ms_per_sample']:.2f} ms/sample on this host, including feature extraction.",
        "- CAFUC2 labels represent synthetic injected anomalies over real baseline telemetry. No real-engine fault evidence, "
        "probability calibration, or separate confirmation set was available.",
        "", "[Integration guide](INTEGRATION.md) · [Results](v2/reports/results.md) · [Sources](SOURCES.md)", "",
    ]
    (v2.parent/"MODEL_CARD.md").write_text("\n".join(card),encoding="utf-8")


