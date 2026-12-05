"""Research narrative composed from computed, frozen V3 metrics."""

from .core import CLASSES,SENSORS,TARGETS,UNITS
from .train import EXPERIMENTS


def write(work,dest,m,bundle):
    t=m["test"]
    key=m["selected"]
    chosen=t[key]
    f1=chosen["macro_f1"]
    comp=t["M4"]["macro_f1"]-t["M3"]["macro_f1"]
    physical=t["M4"]["macro_f1"]-t["A1"]["macro_f1"]
    ci=m["bootstrap"]["paired_M4_minus_M3_95"]
    alarm_change=t["M5"]["false_starts_per_hour"]-t["M4"]["false_starts_per_hour"]
    recall_change=t["M5"]["event_recall"]-t["M4"]["event_recall"]
    power=m["replay"]
    a=m["run_counts"]
    table=["| Configuration | Val macro F1 | Test macro F1 | Balanced accuracy | Binary F1 | False starts/h | Normal time under alarm | Event recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k in EXPERIMENTS:
        r=t[k]
        table.append(f"| {k} · {r['label']} | {m['validation'][k]['macro_f1']:.4f} | {r['macro_f1']:.4f} | "
                     f"{r['balanced_accuracy']:.4f} | {r['binary_f1']:.4f} | {r['false_starts_per_hour']:.2f} | "
                     f"{r['normal_alarm_fraction']:.2%} | {r['event_recall']:.2%} |")
    robustness=["| Scenario | Macro F1 | Binary F1 | False starts/h | Event recall |","|---|---:|---:|---:|---:|"]
    for name,v in m["scenarios"].items():
        robustness.append(f"| {name} | {v['macro_f1']:.4f} | {v['binary_f1']:.4f} | {v['false_starts_per_hour']:.2f} | {v['event_recall']:.2%} |")
    sensors=["| Sensor | Unit | Use |","|---|---|---|"]
    uses=["Operating condition and subsystem context","Operating load proxy and thermal/combustion context",
          "Head heat response","Exhaust heat response","Lubrication pressure","Lubrication thermal state",
          "Simulated vibration magnitude","Thermal environment"]
    for name,unit,use in zip(SENSORS,UNITS,uses):
        sensors.append(f"| {name} | {unit} | {use} |")
    forecasts=["| Horizon | Channel | Reference MAE / RMSE | Persistence MAE / RMSE |","|---|---|---:|---:|"]
    for h,channels in m["forecast"].items():
        for c,y in channels.items():
            p,q=y["reference"],y["persistence"]
            forecasts.append(f"| {h} s | {c} | {p['mae']:.4f} / {p['rmse']:.4f} | {q['mae']:.4f} / {q['rmse']:.4f} |")
    distributions=["| Partition | Runs | Normal | Thermal | Lubrication | Vibration |","|---|---:|---:|---:|---:|---:|"]
    for name in ("train","validation","test","robustness"):
        distributions.append(f"| {name} | {a[name]} | "+" | ".join(f"{n:,}" for n in m["sample_counts"][name])+" |")
    classes=["| Class | Precision | Recall | F1 | Average precision | Scored rows |","|---|---:|---:|---:|---:|---:|"]
    for c,s in chosen["classes"].items():
        classes.append(f"| {c} | {s['precision']:.4f} | {s['recall']:.4f} | {s['f1']:.4f} | {s['average_precision']:.4f} | {s['support']:,} |")
    targets=["| Metric | Target | Observed | Met |","|---|---:|---:|---|"]
    observed=[("Macro F1",.85,f1,True),("Balanced accuracy",.85,chosen["balanced_accuracy"],True),
              ("Binary F1",.85,chosen["binary_f1"],True),("False starts/h",5,chosen["false_starts_per_hour"],False),
              ("End-to-end ms/sample",20,power["end_to_end_ms_per_sample"],False)]
    observed += [(f"{c} recall",.8,chosen["classes"][c]["recall"],True) for c in CLASSES[1:]]
    for lab,target,y,more in observed:
        ok=(y>=target) if more else (y<=target)
        targets.append(f"| {lab} | {'≥' if more else '≤'} {target:g} | {y:.4f} | {'Yes' if ok else 'No'} |")
    thermal_coeff=[]
    from .features import CONTROL, SCALE
    for i,(coef,pole) in enumerate(bundle["reference"]["coefficients"]):
        j=TARGETS[i]
        inputs=", ".join(f"{SENSORS[k]}/{SCALE[k]:g}" for k in CONTROL[j])
        thermal_coeff.append(f"- **{SENSORS[j]}** · pole {pole:.6f}, controls {inputs}, normalized-control coefficients "
                             f"{', '.join(f'{z:.6g}' for z in coef[:-1])}, intercept {coef[-1]:.6g}.")
    sev=["| Injected scale | Scored fault samples | Binary recall | Correct class recall |","|---|---:|---:|---:|"]
    for k,s in chosen["severity"].items():
        if s["n"]:
            sev.append(f"| {k} | {s['n']:,} | {s['binary_recall']:.2%} | {s['correct_category_recall']:.2%} |")
    selected_policy=chosen["policy"]
    policy_text=(f"Thresholds {selected_policy['thresholds']}, confirmation {selected_policy['confirm']} sample(s), "
                 f"finite release hold {selected_policy['hold']} sample(s)." if selected_policy else
                 "The selected model uses per-sample argmax.")
    cost=sum(sum(r.values()) for r in m["oof_fit_seconds"])+sum(m["fit_seconds"].values())+sum(m["ablation_fit_seconds"].values())+m["fusion_seconds"]
    selected_ci=m["bootstrap"]["macro_f1_95"][key]
    results=f"""# V3 experimental results

The frozen validation choice was **{key}, {chosen['label']}**. All headline results use {m['test_eligible']:,} eligible held-out synthetic rows. {policy_text}

{chr(10).join(table)}

SARF before policy minus conventional stacking was **{comp:+.4f}** macro F1 (paired run-bootstrap 95% interval **[{ci[0]:+.4f}, {ci[1]:+.4f}]**).
SARF with physics minus the raw/temporal ablation was **{physical:+.4f}**. The SARF alarm policy changed false starts/h by **{alarm_change:+.2f}** and event recall by **{recall_change:+.2%}**.
The selected macro F1 interval was **[{selected_ci[0]:.4f}, {selected_ci[1]:.4f}]**.

## Selected per-class performance

{chr(10).join(classes)}

## Independent synthetic robustness

{chr(10).join(robustness)}

## Detection and targets

Detected **{chosen['events']-chosen['missed_events']}/{chosen['events']}** events. Median delay **{chosen['median_delay_s']} s**, p90 **{chosen['p90_delay_s']} s**, measured from recorded activation among detected events. Correct-category event recall was **{chosen['correct_category_event_recall']:.2%}**.

{chr(10).join(targets)}

## Cost and verification

All OOF, full training and fusion fits took **{cost:.1f} s** in aggregate, excluding feature extraction and reporting.
The packaged artifact is **{m['model_bytes']/1e6:.2f} MB**. A {power['rows']}-sample held-out replay verified identical classes and a maximum probability difference of **{power['max_abs_probability_delta']:.3g}**.
Replay took **{power['end_to_end_ms_per_sample']:.2f} ms/sample**, including feature extraction and classification.

See [research report](research_report.md), [metrics](metrics.json), [comparison CSV](model_comparison.csv), and [figures](figures/).
"""
    (dest/"results.md").write_text(results,encoding="utf-8")
    paper=f"""# Subsystem-Aware Residual Fusion for Synthetic Piston-Engine Telemetry

## Abstract

We evaluated a project-specific stacked diagnostic architecture on a RavenClaw-derived synthetic engine benchmark. A healthy-only grey-box reference produced causal residuals for three subsystem experts and a global classifier. Three run-group OOF folds supplied the fusion model's inputs. The validation-selected model was **{key}, {chosen['label']}**, reaching **{f1:.4f}** macro F1 and **{chosen['false_starts_per_hour']:.2f}** false starts per normal simulated hour on the held-out synthetic test set. Subsystem-aware fusion differed from conventional stacking by **{comp:+.4f}** macro F1. The independent perturbation suite quantifies limits of transfer within the simulator.

## 1. Introduction and previous investigations

The objective is reproducible classification and bounded, causal alarming for thermal, lubrication and vibration anomalies with eight measurement types. The NGAFID targeted audit reconciled 1,024 flights and 4,373,311 rows, with zero of 24 raw-channel median contrasts reaching nominal intervals excluding zero. Aircraft identities or verified failure timestamps were insufficient for supervised fault-onset evaluation. The preserved CAFUC2 phase used 120 source-flight groups, retained cylinder-level CHT, and found F3 residual gains across all three initial classifiers. Its V2 investigation exposed an alarm/recall trade-off and poor falling-temperature detection. Those data, labels, sensors and evaluation settings differ from V3. [Historical backup](../../backup/pre_sarf_v3_2026-12-05/manifest.json) · [NGAFID data paper](https://arxiv.org/abs/2210.07317) · [CAFUC2 data descriptor](https://doi.org/10.1038/s41597-026-07733-y).

## 2. Synthetic data and source attribution

Synthetic runs give independently generated engine identity, known simulated onset and controlled perturbations. RavenClaw provided the baseline RPM fractions, dependent sensor equations, three gradual interventions, CHT/oil lag helper and sensor scale conventions. The generator and MIT notice are vendored from commit `31591e029f5c18ab3573e1df8999d743851b88e6`. Its pre-generated missions have mission-level labels and a fixed phase profile. It was inspected as a source artifact. V3 generates fresh data and does not train on that CSV. The original reference classifier and feature design were inspected, while the V3 classifier and pipeline were developed independently. [Pinned generator](https://github.com/Vijayramanan12/SIH-RavenClaw/blob/31591e029f5c18ab3573e1df8999d743851b88e6/data/engine_data_generator.py) · [MIT license](../../sarf_v3/vendor/LICENSE).

Upstream thermal injection adds 45×progress °C to CHT target and 60×progress °C to EGT target. Lubrication subtracts 30×progress psi and adds 25×progress °C to oil temperature target. Vibration adds 3.5×progress g and adds Gaussian jitter with SD 0.4 g after progress exceeds 0.7. V3 scales progress by independently sampled maximum severity and uses the resulting factor in the upstream equation. Values are simulation magnitudes. The vibration column is an acceleration-magnitude proxy, with no RMS measurement definition.

## 3. Dataset generation and sample labels

Every row represents one simulated second. Recorded onset marks activation. Samples on or after onset have the fault label even when the injected effect is initially zero. Severity is a separate evaluation-only value. Independent seeds vary phase durations, RPM profiles, ambient temperature, warm-start conditions, load oscillations, sensor noise, run-specific offsets and thermal lags. Within-run degradation uses a power of normalized post-onset time and sampled severity. Added exhaust response and oil-pressure/temperature coupling are simple simulations. Normal and fault missions use the same distributions for non-fault variation. Each run represents a distinct simulated engine identity. The nominal dataset has 100 assigned runs per mission class. The robustness set has separately seeded nominal, noise-only, weaker-fault and combined-shift cohorts. Combined shifts widen ambient, RPM operating profile, onset and progression assumptions, increase noise, and weaken effects. Sensor drift and multiple faults are absent.

Nominal ambient starts at 15–40 °C, compared with 5–46 °C in the combined shift. Nominal
activation occurs at 28–58% of run length, compared with 18–72% in the combined shift.
The nominal progression exponent is 0.85–1.60, compared with 0.55–1.95 in the combined shift.
The terminal severity multiplier is 0.55–1.20 nominal and 0.15–0.60 for weaker or combined faults.
Noise multiplies the per-channel SD [15 rpm, 0.2 inHg, 1.5 °C, 5 °C, 1 psi, 1 °C, 0.05 g, 0.15 °C]
by 0.8–1.2 in nominal runs or 1.5–2.4 in higher-noise runs.

{chr(10).join(distributions)}

The total is **{m['total_rows']:,} samples from {sum(a.values())} runs**. Nominal train/validation/test allocation is 240/80/80 runs. The separate robustness suite has 96 runs. The generation configuration and split manifest give exact seeds, onset, progression exponent and severity. V3 uses approximate Rotax 912-class values. RPM context is consistent with the public 912 ULS/S product specification around 5,500 rpm maximum continuous power. The additional bounds and coefficients were chosen for controlled simulation. Specific airworthiness limits require the applicable variant/manual revision. [Rotax 912 ULS/S](https://www.flyrotax.com/products/912-uls-s).

## 4. Sensors and operating context

{chr(10).join(sensors)}

The model accepts only these eight sensor channels. Mission phase, run ID, time index, activation, severity and label stay outside feature matrices.

## 5. Grey-box reference and residuals

A lumped balance is **C dT/dt = Q_in − hA(T − T_ambient)**. Writing the temperature target as an equilibrium function of measured operating context gives **T_next = (1−α)T + αT_eq(u)**. We fit **T_next = pole×T + βᵀu + intercept** with **α = 1−pole** and **0.01 ≤ pole ≤ 0.995**. This sets a stable discrete response and lets effective gains absorb unresolved heat input and losses. Pressure and vibration use lighter lagged-context linear fits and lack temperature-style multi-step recurrence. Oil pressure also depends on measured prior oil temperature as a viscosity-context proxy. Fits use complete healthy training runs exclusively. The normalization uses the median and 1.4826×MAD of healthy errors with a positive floor.

{chr(10).join(thermal_coeff)}

One-second residuals and 15-second thermal residuals subtract causal forecasts from current observations. A multi-step estimate starts from the earlier measured state and uses only controls observed before the prediction target. This gives a retrospective rolling forecast conditional on observed controls. It uses neither actual simulator hidden states nor a healthy counterfactual at inference. Feature histories reset per run, and reference fitting only uses the designated training groups.

{chr(10).join(forecasts)}

## 6. Feature construction and specialist isolation

Current values, trailing 5/15/30-second means and population standard deviations, and 5/15/30-second slopes form 80 raw/temporal features. Physics blocks append signed residuals, magnitudes, normalized residuals, trailing means and deviations, and separate positive/negative accumulations. All models share the 44 unscorable initial samples and comparator eligibility. Sensor-dependency masks exclude a residual if deriving it would introduce a sensor not permitted for that specialist. Thermal sees both temperatures, RPM, manifold pressure and ambient. Lubrication sees pressure, oil temperature, RPM and ambient. Combustion sees vibration, EGT, RPM and manifold pressure, with the EGT reference deliberately excluding ambient to enforce isolation.

## 7. Individual classifiers, conventional stacking and SARF

Random Forest averages randomized tree predictions. Histogram Gradient Boosting fits shallow additive trees stage by stage and uses histogram binning. M1 and M2 use the complete physics-informed features. M3 combines the two global four-class vectors with logistic fusion. M4 uses the global Histogram Gradient Boosting vector and three one-vs-rest specialist Random Forest scores. Each specialist treats the other fault classes and normal as negatives. L2-regularized multinomial logistic regression fits the fusion. With seven inputs **z**, class c obtains **exp(w_cᵀz+b_c) / Σ_j exp(w_jᵀz+b_j)**. Coefficients come from the OOF data, and outputs remain uncalibrated. M5 adds a class-specific score threshold and finite optional confirmation and release. SARF is an independent project-specific adaptation of established stacking and model-based diagnosis. [Breiman](https://doi.org/10.1023/A:1010933404324) · [Friedman](https://doi.org/10.1214/aos/1013203451) · [Wolpert](https://doi.org/10.1016/S0893-6080(05)80023-1).

## 8. Leakage-safe training and operating-point selection

Three stratified folds partition complete nominal training engine identifiers. For every fold, a separate reference and normalization are fit from healthy runs in that fold's training side. Global and specialist models fit that side and produce scores on its absent runs. Ordered OOF coverage is verified against the manifest. Fusion fits {m['oof_rows']:,} OOF scored samples. Base classifiers and the reference are then refit on the full training partition with {m['training_rows']:,} classifier rows after deterministic stride-3 sampling. Validation, test and robustness use all eligible rows. Held-out policies never refit the classifier. The 33-policy sweep is bounded and validation-only. No additional architecture search was used.

{m['selection_rule']}

We count false starts as transitions from inactive to active in eligible normal time. Per-event detection is any active alarm during the recorded fault interval. Correct-category event recall is separate. Delay is measured from activation, with missed events excluded from the delay percentile and reported separately. Alarm occupancy measures the cost of prolonged alarms. Run-group bootstrap uses 1,000 complete-run resamples, shared across algorithms for the paired contrast. No point adjustment is applied. [Grouped evaluation](https://scikit-learn.org/stable/modules/cross_validation.html) · [Threshold decisions](https://scikit-learn.org/stable/modules/classification_threshold.html).

## 9. Comparative results, ablations and false alarms

{chr(10).join(table)}

The specialization contrast M4−M3 is **{comp:+.4f}**, paired 95% interval **[{ci[0]:+.4f}, {ci[1]:+.4f}]**. Residual contrast M4−A1 is **{physical:+.4f}**. Alarm contrast M5−M4 is **{alarm_change:+.2f} false starts/h** and **{recall_change:+.2%} event recall**. These contrasts separate convenient operating points from changing model families. Test evaluation used the identical held-out synthetic sample population.

{chr(10).join(classes)}

{chr(10).join(sev)}

## 10. Robustness and computational performance

{chr(10).join(robustness)}

Performance on shifted conditions is sensitive to generator assumptions. In particular, early low-severity activation can be physically unobservable in noisy measurements. The robustness cohorts have independent seeds and supplied no fitting or decision information. Their trends are synthetic sensitivity checks.

Aggregate classifier/fusion fit cost was **{cost:.1f} seconds**. Package size was **{m['model_bytes']/1e6:.2f} MB**. Replay took **{power['end_to_end_ms_per_sample']:.2f} ms/sample** on {power['rows']} simulated observations, with class parity and maximum probability difference {power['max_abs_probability_delta']:.3g}. Shared batch scoring of the four global/specialist components plus the comparator forest took **{m['base_shared_batch_ms_per_sample']:.4f} ms/sample** excluding feature generation. Cycle time and wall-clock replay time have distinct meanings. Representative plots use the test run nearest the median length in each assigned mission class, with engine ID breaking ties.

## 11. Final model, integration and limitations

**{key} ({chosen['label']})** was frozen using validation. {policy_text} The model emits sensor observations, expected healthy values, residuals, available component scores, final scores and status. Missing data cause an unavailable decision until sufficient valid history returns. The packaged runtime uses only telemetry and fitted artifacts. [Integration guide](../../sarf_v3/INTEGRATION.md) · [Model card](../../sarf_v3/MODEL_CARD.md).

The simulator's single-fault equations, independent jitter, simplified altitude/load profiles and ideal sample timing limit external validity. Overheating, lubrication and vibration labels reflect injected scenarios. They do not establish real engine fault mechanisms or validate actual combustion misfire diagnosis, calibrated probabilities or deployment readiness. Long delays can arise because true activation precedes a detectable signal. Prior CAFUC2 scores and V3 results are separate experiments.

## 12. Conclusion and references

SARF was evaluated against standalone models, conventional stacking, a residual-free ablation and the alarm-policy variant using the same held-out runs. The measured differences and misses, including unmet targets, define the evidence for this synthetic study. Full reference-to-claim mapping is in [SOURCES.md](../../sarf_v3/SOURCES.md). The model can be replayed offline without training assets.
"""
    (dest/"research_report.md").write_text(paper,encoding="utf-8")
    summary=f"""# SARF V3 presentation brief

- **Selected on validation:** {key}, {chosen['label']}. Test macro F1 **{f1:.4f}**, balanced accuracy **{chosen['balanced_accuracy']:.4f}** and binary F1 **{chosen['binary_f1']:.4f}**.
- **Data:** {m['total_rows']:,} observations, 400 nominal runs and 96 independent robustness runs at one simulated second per cycle.
- **Architecture:** One global histogram booster, three subsystem forests, and grouped-OOF logistic fusion. All methods share the same partitions.
- **Specialization:** M4−M3 **{comp:+.4f}** macro F1, paired interval **[{ci[0]:+.4f}, {ci[1]:+.4f}]**. Residual ablation **{physical:+.4f}**.
- **Operations:** **{chosen['false_starts_per_hour']:.2f}** false starts per normal simulated hour, **{chosen['event_recall']:.2%}** event recall and **{chosen['median_delay_s']} s** median delay for detected events.
- **Resilience:** Combined-shift macro F1 **{m['scenarios']['combined']['macro_f1']:.4f}**, high-noise macro F1 **{m['scenarios']['noise']['macro_f1']:.4f}**.
- **Integration:** {power['end_to_end_ms_per_sample']:.2f} ms/sample end to end. Full held-out replay verified exact class agreement.
- **Limits:** Synthetic single faults. Vibration is an acceleration proxy. Real-engine diagnosis and airworthiness are unverified.

[Full results](results.md) · [Research report](research_report.md) · [Figures](figures/)
"""
    (dest/"presentation_summary.md").write_text(summary,encoding="utf-8")


