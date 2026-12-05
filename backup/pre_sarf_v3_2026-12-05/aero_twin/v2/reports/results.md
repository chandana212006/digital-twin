# AERO-TWIN V2 results

**Final · Histogram Gradient Boosting / F3**. Selected on 16 original source-flight groups.
Validation macro F1 0.6263, false starts/h 22.64, event recall 50.5%.
Threshold tuning alone selected histogram_gradient_boosting_F3 at validation F1 0.6263. 7 additional classifier fits. Not evaluated. XGBoost was absent and pip could not resolve a compatible distribution from the official index.

## Original benchmark and exploratory reuse

V1 retains the nine original held-out comparisons and the established F3 benefit. V2 froze its selection before evaluating the same 627,540 test rows. Those results are exploratory.

| Measure | V1 forest / F3 | Final |
|---|---:|---:|
| Macro F1 | 0.4861 | 0.6140 |
| Accuracy | 0.9077 | 0.9751 |
| Balanced accuracy | 0.6236 | 0.5827 |
| Binary F1 | 0.1780 | 0.3753 |
| Binary precision | 0.1087 | 0.3825 |
| Binary recall | 0.4910 | 0.3683 |
| Normal alarm fraction | 0.0832 | 0.0123 |
| Event recall | 0.5072 | 0.4480 |
| Normal recall | 0.9168 | 0.9877 |
| Throttle recall | 0.4160 | 0.2942 |
| Thermal recall | 0.5378 | 0.4661 |
| Thermal rise recall | 0.9731 | 0.9208 |
| Thermal drop recall | 0.0916 | 0.0000 |
| False alarm starts/h | 81.3752 | 24.3985 |
| End-to-end replay latency (ms/sample) | 4.2894 | 5.5665 |
| Detected-event median delay (s) | 0.0000 | 1.0000 |
| Detected-event p90 delay (s) | 2.0000 | 3.0000 |

False starts fell by **56.98/h (70.0%)**. Final detected 870/1,942 events. Full backend replay verified 6,973/7,003 rows with batch parity in 5.57 ms/sample.
The selected estimator used 15.58 s to fit and 50.19 µs/sample in batch probability inference. The final package artifact is 0.44 MB.

## Validation decision and equal-budget comparison

Eligibility retained at least 46.8% event recall and 30.6% throttle point recall, with normal alarm occupancy no higher than V1. The Pareto selection prioritized the 34.74/h false alarm budget where attainable. The remaining trade-off used macro F1, binary F1, event recall and thermal drop recall. Throttle activation is immediate for threshold policies. Finite release hysteresis is at most two seconds following the last qualifying trigger.

| Candidate | Best event recall under shared FA budget | Lowest FA/h at final event recall ±3 points |
|---|---:|---:|
| Logistic Regression / F3 | 27.0% | — |
| Random Forest / F3 | 45.7% | 110.07 |
| Histogram Gradient Boosting / F3 | 51.2% | 20.29 |
| Reweighted Random Forest / F4 | 42.8% | — |
| Extra Trees / F4 | 41.7% | — |
| Hierarchical Histogram Gradient Boosting / F4 | 56.7% | 26.83 |
| Noise-augmented Extra Trees / F4 | 31.6% | 49.20 |
| Histogram Gradient Boosting with fall specialist / F4 | 50.7% | 23.56 |

At the 10/h aspirational budget with the same occupancy and throttle constraints, the best tested validation event recall was 37.2%. The selected policy maintained 50.5% at a higher alarm rate.

## Diagnostic findings

Normal prevalence was 97.96% on eligible training rows and 52.89% after V1 sampling. Validation V1 median thermal scores were 0.936 for rises, 0.239 for drops, and 0.207 in normal rows. Prior adjustment and per-family false starts are recorded in [development diagnostics](development_diagnostics.json). Similar false-start counts across normal intervals in all four variant families point to score overlap across routine operation.

Short forecasts restart from recent CHT. The V1 matched residual audit found mean absolute errors of 0.186 °F injected versus 0.154 °F paired at 1 s for falling thermal events. At 30 s these were 5.006 °F versus 4.475 °F. Longer horizons increase the absolute deviation and the normal background. Artificial boundary steps, temperature rounding and injected noise can influence detection.

## Separate validation perturbations

| Perturbation | V1 macro F1 | Final macro F1 |
|---|---:|---:|
| clean | 0.4908 | 0.6157 |
| lower_noise | 0.2331 | 0.4525 |
| V1_noise | 0.0162 | 0.2826 |

The V1 noise standard deviations were 20 rpm, 0.10 US gal/h and 0.5 °F. Native normal absolute 1-s changes had medians of 3 rpm, 0.03 US gal/h and 0.1 °F. This is a severe RMS white-noise stressor relative to CAFUC2 dynamics, with independent Gaussian samples every second. The lower stress uses 2 rpm, 0.02 US gal/h and 0.1 °F. Manufacturer documentation supports the parameter units. CAFUC2 lacks installed-sensor error spectra to establish field realism.

## Grouped feature importance

| Perturbed input block | Final validation macro F1 decrease |
|---|---:|
| RPM | +0.0317 |
| fuel | +0.0245 |
| CHT | +0.2742 |
| RPM and fuel | +0.0513 |

Results come from four representative validation source groups and shared rows. Rolling features and thermal forecasts were recomputed after permuting raw signals. Conditional blocked perturbations retain within-block timing and some operating dependence. They can still disrupt physical relationships at boundaries. Importance describes this model's sensitivity, with no causal interpretation.

## Engineering targets

| Measure | Target | Observed | Met |
|---|---:|---:|---|
| Macro F1 | >= 0.7 | 0.6140 | No |
| Binary F1 | >= 0.5 | 0.3753 | No |
| False starts/h | <= 10 | 24.3985 | No |
| Event recall | >= 0.7 | 0.4480 | No |
| Thermal drop recall | >= 0.6 | 0.0000 | No |
| End-to-end ms/sample | <= 10 | 5.5665 | Yes |

## Confidence and limits

| Exploratory test metric | Paired 95% interval for final minus V1 |
|---|---:|
| macro f1 | [+0.1085, +0.1454] |
| binary f1 | [+0.1645, +0.2238] |
| false alarms per normal hour | [-83.2256, -35.7821] |
| event recall | [-0.1100, -0.0119] |
| normal alarm fraction | [-0.1013, -0.0463] |

The 1,000 paired bootstrap draws resample original source flights with all variants together. Validation intervals describe the selected policy on its selection partition. The reused test set has prior exposure. Grouped cross-validation was omitted to keep the fit budget bounded. No independent follow-up data were added.

CAFUC2 is real baseline telemetry with synthetic faults. Real-engine fault performance, hardware noise behavior and aircraft deployment readiness remain unverified.
