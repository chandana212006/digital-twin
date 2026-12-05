# CAFUC2 release audit and subgroup results

## Pairing and metadata

Pairing used unique row-aligned trajectory hashes. Metadata provided this independent check.

| Family | Variants | Files with metadata | Source matches / segments | Files with exact label agreement |
|---|---:|---:|---:|---:|
| throttle | 120 | 120 | 5905 / 5905 | 0 |
| thermal_rise | 120 | 120 | 382 / 382 | 120 |
| thermal_drop | 120 | 120 | 382 / 382 | 119 |

Throttle row labels cover 22,924 rows outside logged intervals. Only 9 metadata rows lack a row label. Thermal-drop row labels cover 6 additional rows. Metadata confirms flight pairing. The main benchmark uses released row labels for event boundaries.

## Injection signatures

Raw sensor differences are calculated against the same rows of the verified normal flight. The boundary statistic is the median across flights of the per-flight 90th percentile across label onsets and offsets. Off-grid percentages use the benchmark's uniform input precision.

| Family | Sensor | Changed labelled / outside rows | Signed delta p10 / median / p90 | Boundary step injected / paired | Off-grid injected / paired |
|---|---|---:|---:|---:|---:|
| throttle | E1 RPM | 15,493 / 305 | -16.69 / 0.1 / 18.55 | 16.78 / 13.52 | 92.3% / 90.7% |
| throttle | E1 FFlow | 15,325 / 298 | -0.135 / 0.005 / 0.15 | 0.16 / 0.15 | 17.8% / 3.7% |
| throttle | E1 CHT1 | 21,762 / 62 | -1.165 / 0.01 / 1.275 | 0.89 / 0.37 | 92.8% / 90.4% |
| throttle | E1 CHT2 | 21,832 / 52 | -1.2 / 0.01 / 1.28 | 0.90 / 0.37 | 92.9% / 90.7% |
| throttle | E1 CHT3 | 21,874 / 94 | -1.145 / 0.01 / 1.19 | 0.87 / 0.36 | 92.7% / 90.3% |
| throttle | E1 CHT4 | 21,933 / 42 | -1.18 / 0.01 / 1.25 | 0.88 / 0.37 | 92.5% / 90.1% |
| thermal_rise | E1 RPM | 0 / 0 | – | 8.69 / 8.69 | 91.2% / 91.2% |
| thermal_rise | E1 FFlow | 0 / 0 | – | 0.11 / 0.11 | 3.1% / 3.1% |
| thermal_rise | E1 CHT1 | 10,922 / 0 | 1.653 / 9.612 / 20.3069 | 18.59 / 0.24 | 95.8% / 90.3% |
| thermal_rise | E1 CHT2 | 11,462 / 0 | 1.6643 / 9.5495 / 20.4307 | 19.98 / 0.27 | 96.3% / 90.5% |
| thermal_rise | E1 CHT3 | 10,800 / 0 | 1.61 / 9.2535 / 19.965 | 17.16 / 0.24 | 95.5% / 90.1% |
| thermal_rise | E1 CHT4 | 11,260 / 0 | 1.6708 / 9.5315 / 20.3559 | 18.87 / 0.25 | 96.2% / 90.5% |
| thermal_drop | E1 RPM | 0 / 0 | – | 9.02 / 9.02 | 91.4% / 91.4% |
| thermal_drop | E1 FFlow | 0 / 0 | – | 0.10 / 0.10 | 3.5% / 3.5% |
| thermal_drop | E1 CHT1 | 10,129 / 1 | -3.255 / -1.426 / -0.311 | 2.85 / 0.24 | 95.7% / 90.7% |
| thermal_drop | E1 CHT2 | 9,702 / 4 | -3.2729 / -1.429 / -0.311 | 2.74 / 0.26 | 95.2% / 90.6% |
| thermal_drop | E1 CHT3 | 10,549 / 5 | -3.275 / -1.423 / -0.31 | 3.01 / 0.24 | 95.3% / 90.1% |
| thermal_drop | E1 CHT4 | 10,098 / 0 | -3.287 / -1.454 / -0.3167 | 2.73 / 0.25 | 95.2% / 89.6% |

## Residual magnitude on modified cylinders

| Thermal family | Horizon (s) | Mean absolute residual injected / paired (°F) |
|---|---:|---:|
| thermal_drop | 1 | 0.186 / 0.154 |
| thermal_drop | 5 | 0.896 / 0.748 |
| thermal_drop | 30 | 5.006 / 4.475 |
| thermal_rise | 1 | 1.695 / 0.139 |
| thermal_rise | 5 | 2.629 / 0.664 |
| thermal_rise | 30 | 10.050 / 3.902 |

Each horizon uses past measured controls and starts from one earlier CHT observation. Longer horizons let errors accumulate under normal conditions too. Residual magnitudes alone therefore give only a descriptive check for masking by frequent temperature corrections.

## Aircraft subgroups

| Held-out aircraft type | Macro F1 |
|---|---:|
| C172R | 0.4529 |
| C172S | 0.5116 |
| SR20 | 0.4663 |
| SR20G6 | 0.5780 |

Aircraft subgroups use the original grouped benchmark. All four aircraft types were represented in training. The separate aircraft-held-out experiment uses different training groups.

## Binary results for all classifiers

| Classifier and features | F1 | False starts/h | Event recall | Median delay (s) | Missed |
|---|---:|---:|---:|---:|---:|
| Logistic Regression / F1 | 0.0391 | 10.67 | 66.68% | 0.0 | 647 |
| Logistic Regression / F2 | 0.0640 | 55.36 | 38.62% | 0.0 | 1192 |
| Logistic Regression / F3 | 0.1660 | 75.85 | 41.04% | 0.0 | 1145 |
| Random Forest / F1 | 0.0399 | 139.73 | 44.28% | 0.0 | 1082 |
| Random Forest / F2 | 0.1476 | 135.89 | 53.19% | 0.0 | 909 |
| Random Forest / F3 | 0.1780 | 81.38 | 50.72% | 0.0 | 957 |
| Histogram Gradient Boosting / F1 | 0.0401 | 134.93 | 63.34% | 0.0 | 712 |
| Histogram Gradient Boosting / F2 | 0.1221 | 279.96 | 83.99% | 0.0 | 311 |
| Histogram Gradient Boosting / F3 | 0.1334 | 241.39 | 83.42% | 0.0 | 322 |

## Boundary sensitivity

As a diagnostic, score the cached predictions after excluding two samples on either side of each labelled onset or offset. This changes test prevalence and can remove entire brief throttle events. It provides a descriptive check without tuning or retraining.

Removed normal/throttle/thermal rows: [7265, 6678, 470].

| Model and features | Full test macro F1 | Macro F1 outside edge windows |
|---|---:|---:|
| Logistic Regression / F1 | 0.1852 | 0.1785 |
| Logistic Regression / F2 | 0.3055 | 0.2980 |
| Logistic Regression / F3 | 0.4147 | 0.3978 |
| Random Forest / F1 | 0.2853 | 0.2795 |
| Random Forest / F2 | 0.4556 | 0.4341 |
| Random Forest / F3 | 0.4861 | 0.4575 |
| Histogram Gradient Boosting / F1 | 0.2336 | 0.2274 |
| Histogram Gradient Boosting / F2 | 0.3953 | 0.3717 |
| Histogram Gradient Boosting / F3 | 0.4158 | 0.3885 |
