# Subsystem-Aware Residual Fusion for Synthetic Piston-Engine Telemetry

## Abstract

We evaluated a project-specific stacked diagnostic architecture on a RavenClaw-derived synthetic engine benchmark. A healthy-only grey-box reference produced causal residuals for three subsystem experts and a global classifier. Three run-group OOF folds supplied the fusion model's inputs. The validation-selected model was **M5, SARF (alarm policy)**, reaching **0.8868** macro F1 and **10.69** false starts per normal simulated hour on the held-out synthetic test set. Subsystem-aware fusion differed from conventional stacking by **+0.0216** macro F1. The independent perturbation suite quantifies limits of transfer within the simulator.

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

| Partition | Runs | Normal | Thermal | Lubrication | Vibration |
|---|---:|---:|---:|---:|---:|
| train | 240 | 66,881 | 16,577 | 16,032 | 15,950 |
| validation | 80 | 21,319 | 5,870 | 5,489 | 5,463 |
| test | 80 | 21,697 | 5,722 | 5,912 | 5,659 |
| robustness | 96 | 26,442 | 6,180 | 6,197 | 6,754 |

The total is **238,144 samples from 496 runs**. Nominal train/validation/test allocation is 240/80/80 runs. The separate robustness suite has 96 runs. The generation configuration and split manifest give exact seeds, onset, progression exponent and severity. V3 uses approximate Rotax 912-class values. RPM context is consistent with the public 912 ULS/S product specification around 5,500 rpm maximum continuous power. The additional bounds and coefficients were chosen for controlled simulation. Specific airworthiness limits require the applicable variant/manual revision. [Rotax 912 ULS/S](https://www.flyrotax.com/products/912-uls-s).

## 4. Sensors and operating context

| Sensor | Unit | Use |
|---|---|---|
| rpm | rev/min | Operating condition and subsystem context |
| map_inhg | inHg absolute | Operating load proxy and thermal/combustion context |
| cht_c | °C | Head heat response |
| egt_c | °C | Exhaust heat response |
| oil_press_psi | psi | Lubrication pressure |
| oil_temp_c | °C | Lubrication thermal state |
| vibration_g | g | Simulated vibration magnitude |
| ambient_c | °C | Thermal environment |

The model accepts only these eight sensor channels. Mission phase, run ID, time index, activation, severity and label stay outside feature matrices.

## 5. Grey-box reference and residuals

A lumped balance is **C dT/dt = Q_in − hA(T − T_ambient)**. Writing the temperature target as an equilibrium function of measured operating context gives **T_next = (1−α)T + αT_eq(u)**. We fit **T_next = pole×T + βᵀu + intercept** with **α = 1−pole** and **0.01 ≤ pole ≤ 0.995**. This sets a stable discrete response and lets effective gains absorb unresolved heat input and losses. Pressure and vibration use lighter lagged-context linear fits and lack temperature-style multi-step recurrence. Oil pressure also depends on measured prior oil temperature as a viscosity-context proxy. Fits use complete healthy training runs exclusively. The normalization uses the median and 1.4826×MAD of healthy errors with a positive floor.

- **cht_c** · pole 0.953549, controls rpm/5500, map_inhg/28, ambient_c/40, normalized-control coefficients 1.44744, 1.40573, 0.137692, intercept 2.30736.
- **egt_c** · pole 0.843602, controls rpm/5500, map_inhg/28, normalized-control coefficients 47.9289, 47.203, intercept 30.3015.
- **oil_press_psi** · pole 0.000000, controls rpm/5500, oil_temp_c/110, ambient_c/40, normalized-control coefficients 13.3976, -8.23372, -5.48107, intercept 54.4138.
- **oil_temp_c** · pole 0.972074, controls rpm/5500, ambient_c/40, normalized-control coefficients 1.43615, 0.318894, intercept 1.10294.
- **vibration_g** · pole 0.000000, controls rpm/5500, map_inhg/28, normalized-control coefficients 0.179696, 0.188165, intercept 0.124432.

One-second residuals and 15-second thermal residuals subtract causal forecasts from current observations. A multi-step estimate starts from the earlier measured state and uses only controls observed before the prediction target. This gives a retrospective rolling forecast conditional on observed controls. It uses neither actual simulator hidden states nor a healthy counterfactual at inference. Feature histories reset per run, and reference fitting only uses the designated training groups.

| Horizon | Channel | Reference MAE / RMSE | Persistence MAE / RMSE |
|---|---|---:|---:|
| 1 s | cht_c | 1.6455 / 2.0777 | 1.6836 / 2.1261 |
| 1 s | egt_c | 5.4720 / 6.8772 | 5.8752 / 7.3984 |
| 1 s | oil_press_psi | 1.6646 / 2.0216 | 1.1028 / 1.3847 |
| 1 s | oil_temp_c | 1.0973 / 1.3785 | 1.1207 / 1.4088 |
| 1 s | vibration_g | 0.0739 / 0.0922 | 0.0545 / 0.0690 |
| 15 s | cht_c | 2.8844 / 3.6151 | 3.5660 / 4.7630 |
| 15 s | egt_c | 12.9478 / 15.9155 | 26.7016 / 39.9241 |
| 15 s | oil_temp_c | 1.5520 / 1.9630 | 2.6585 / 3.4745 |

## 6. Feature construction and specialist isolation

Current values, trailing 5/15/30-second means and population standard deviations, and 5/15/30-second slopes form 80 raw/temporal features. Physics blocks append signed residuals, magnitudes, normalized residuals, trailing means and deviations, and separate positive/negative accumulations. All models share the 44 unscorable initial samples and comparator eligibility. Sensor-dependency masks exclude a residual if deriving it would introduce a sensor not permitted for that specialist. Thermal sees both temperatures, RPM, manifold pressure and ambient. Lubrication sees pressure, oil temperature, RPM and ambient. Combustion sees vibration, EGT, RPM and manifold pressure, with the EGT reference deliberately excluding ambient to enforce isolation.

## 7. Individual classifiers, conventional stacking and SARF

Random Forest averages randomized tree predictions. Histogram Gradient Boosting fits shallow additive trees stage by stage and uses histogram binning. M1 and M2 use the complete physics-informed features. M3 combines the two global four-class vectors with logistic fusion. M4 uses the global Histogram Gradient Boosting vector and three one-vs-rest specialist Random Forest scores. Each specialist treats the other fault classes and normal as negatives. L2-regularized multinomial logistic regression fits the fusion. With seven inputs **z**, class c obtains **exp(w_cᵀz+b_c) / Σ_j exp(w_jᵀz+b_j)**. Coefficients come from the OOF data, and outputs remain uncalibrated. M5 adds a class-specific score threshold and finite optional confirmation and release. SARF is an independent project-specific adaptation of established stacking and model-based diagnosis. [Breiman](https://doi.org/10.1023/A:1010933404324) · [Friedman](https://doi.org/10.1214/aos/1013203451) · [Wolpert](https://doi.org/10.1016/S0893-6080(05)80023-1).

## 8. Leakage-safe training and operating-point selection

Three stratified folds partition complete nominal training engine identifiers. For every fold, a separate reference and normalization are fit from healthy runs in that fold's training side. Global and specialist models fit that side and produce scores on its absent runs. Ordered OOF coverage is verified against the manifest. Fusion fits 35,036 OOF scored samples. Base classifiers and the reference are then refit on the full training partition with 35,036 classifier rows after deterministic stride-3 sampling. Validation, test and robustness use all eligible rows. Held-out policies never refit the classifier. The 33-policy sweep is bounded and validation-only. No additional architecture search was used.

Among M1-M5, require <=5 false starts/h, >=0.80 event recall if attainable; maximize macro F1 + 0.1*event recall + 0.1*binary F1 - 0.008*min(false starts/h,40).

We count false starts as transitions from inactive to active in eligible normal time. Per-event detection is any active alarm during the recorded fault interval. Correct-category event recall is separate. Delay is measured from activation, with missed events excluded from the delay percentile and reported separately. Alarm occupancy measures the cost of prolonged alarms. Run-group bootstrap uses 1,000 complete-run resamples, shared across algorithms for the paired contrast. No point adjustment is applied. [Grouped evaluation](https://scikit-learn.org/stable/modules/cross_validation.html) · [Threshold decisions](https://scikit-learn.org/stable/modules/classification_threshold.html).

## 9. Comparative results, ablations and false alarms

| Configuration | Val macro F1 | Test macro F1 | Balanced accuracy | Binary F1 | False starts/h | Normal time under alarm | Event recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1 · Random Forest | 0.8638 | 0.8549 | 0.8565 | 0.8668 | 111.70 | 13.37% | 100.00% |
| M2 · Histogram Gradient Boosting | 0.8673 | 0.8719 | 0.8638 | 0.8805 | 76.65 | 9.42% | 100.00% |
| M3 · Conventional stacking | 0.8495 | 0.8419 | 0.8601 | 0.8600 | 109.92 | 19.12% | 100.00% |
| M4 · SARF (argmax) | 0.8592 | 0.8635 | 0.8761 | 0.8801 | 133.29 | 14.96% | 100.00% |
| M5 · SARF (alarm policy) | 0.8863 | 0.8868 | 0.8511 | 0.8839 | 10.69 | 2.23% | 100.00% |
| A1 · SARF without residuals | 0.8491 | 0.8543 | 0.8699 | 0.8720 | 149.73 | 16.83% | 100.00% |

The specialization contrast M4−M3 is **+0.0216**, paired 95% interval **[+0.0073, +0.0385]**. Residual contrast M4−A1 is **+0.0092**. Alarm contrast M5−M4 is **-122.59 false starts/h** and **+0.00% event recall**. These contrasts separate convenient operating points from changing model families. Test evaluation used the identical held-out synthetic sample population.

| Class | Precision | Recall | F1 | Average precision | Scored rows |
|---|---:|---:|---:|---:|---:|
| Normal | 0.8443 | 0.9777 | 0.9061 | 0.9633 | 18,177 |
| Overheating / thermal degradation | 0.9248 | 0.7246 | 0.8125 | 0.8986 | 5,722 |
| Lubrication degradation | 0.9943 | 0.7994 | 0.8863 | 0.9536 | 5,912 |
| Misfire-related vibration anomaly | 0.9853 | 0.9026 | 0.9422 | 0.9673 | 5,659 |

| Injected scale | Scored fault samples | Binary recall | Correct class recall |
|---|---:|---:|---:|
| 0–0.1 | 3,107 | 24.91% | 23.79% |
| 0.1–0.3 | 4,414 | 79.66% | 79.66% |
| 0.3–0.6 | 5,735 | 99.18% | 99.18% |
| 0.6–2 | 4,037 | 100.00% | 100.00% |

## 10. Robustness and computational performance

| Scenario | Macro F1 | Binary F1 | False starts/h | Event recall |
|---|---:|---:|---:|---:|
| combined | 0.7008 | 0.6695 | 24.62 | 94.44% |
| noise | 0.8408 | 0.8399 | 9.60 | 100.00% |
| nominal | 0.8709 | 0.8715 | 15.27 | 100.00% |
| weak | 0.7417 | 0.7258 | 9.95 | 88.89% |

Performance on shifted conditions is sensitive to generator assumptions. In particular, early low-severity activation can be physically unobservable in noisy measurements. The robustness cohorts have independent seeds and supplied no fitting or decision information. Their trends are synthetic sensitivity checks.

Aggregate classifier/fusion fit cost was **238.6 seconds**. Package size was **2.35 MB**. Replay took **15.92 ms/sample** on 502 simulated observations, with class parity and maximum probability difference 2.22e-16. Shared batch scoring of the four global/specialist components plus the comparator forest took **0.1159 ms/sample** excluding feature generation. Cycle time and wall-clock replay time have distinct meanings. Representative plots use the test run nearest the median length in each assigned mission class, with engine ID breaking ties.

## 11. Final model, integration and limitations

**M5 (SARF (alarm policy))** was frozen using validation. Thresholds [0.77, 0.77, 0.84], confirmation 3 sample(s), finite release hold 3 sample(s). The model emits sensor observations, expected healthy values, residuals, available component scores, final scores and status. Missing data cause an unavailable decision until sufficient valid history returns. The packaged runtime uses only telemetry and fitted artifacts. [Integration guide](../../sarf_v3/INTEGRATION.md) · [Model card](../../sarf_v3/MODEL_CARD.md).

The simulator's single-fault equations, independent jitter, simplified altitude/load profiles and ideal sample timing limit external validity. Overheating, lubrication and vibration labels reflect injected scenarios. They do not establish real engine fault mechanisms or validate actual combustion misfire diagnosis, calibrated probabilities or deployment readiness. Long delays can arise because true activation precedes a detectable signal. Prior CAFUC2 scores and V3 results are separate experiments.

## 12. Conclusion and references

SARF was evaluated against standalone models, conventional stacking, a residual-free ablation and the alarm-policy variant using the same held-out runs. The measured differences and misses, including unmet targets, define the evidence for this synthetic study. Full reference-to-claim mapping is in [SOURCES.md](../../sarf_v3/SOURCES.md). The model can be replayed offline without training assets.
