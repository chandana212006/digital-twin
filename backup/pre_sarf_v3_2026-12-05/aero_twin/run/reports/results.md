# AERO-TWIN benchmark

Main benchmark

**Selected on validation** · Random Forest / F3 (macro F1 0.4857). Held-out macro F1 0.4861 (95% flight bootstrap CI 0.4642 to 0.5140).

## Three-class test results

| Classifier | Features | Val F1 | Test F1 | Accuracy | Balanced accuracy | Fit (s) | Batch (µs/row) |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | F1 | 0.1924 | 0.1852 | 0.3485 | 0.3466 | 0.49 | 0.27 |
| Logistic Regression | F2 | 0.2810 | 0.3055 | 0.7251 | 0.4378 | 8.50 | 0.69 |
| Logistic Regression | F3 | 0.4013 | 0.4147 | 0.9134 | 0.4979 | 16.59 | 1.14 |
| Random Forest | F1 | 0.2807 | 0.2853 | 0.6788 | 0.3599 | 7.73 | 4.12 |
| Random Forest | F2 | 0.4415 | 0.4556 | 0.8924 | 0.5936 | 25.86 | 2.82 |
| Random Forest | F3 | 0.4857 | 0.4861 | 0.9077 | 0.6236 | 45.26 | 2.81 |
| Histogram Gradient Boosting | F1 | 0.2361 | 0.2336 | 0.4895 | 0.3568 | 2.10 | 19.46 |
| Histogram Gradient Boosting | F2 | 0.3984 | 0.3953 | 0.8302 | 0.6280 | 9.50 | 42.68 |
| Histogram Gradient Boosting | F3 | 0.4266 | 0.4158 | 0.8407 | 0.6573 | 15.58 | 50.19 |

## Does physics help?

| Classifier | F3 − F2 macro F1 | Paired 95% CI | Interpretation |
|---|---:|---:|---|
| Logistic Regression | +0.1092 | [+0.0857, +0.1400] | Improvement |
| Random Forest | +0.0305 | [+0.0142, +0.0480] | Improvement |
| Histogram Gradient Boosting | +0.0205 | [+0.0117, +0.0303] | Improvement |

## Binary operational comparison

| Detector | Precision | Recall | F1 | False starts/h | Event recall | Median / p90 delay (s) | Missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Threshold | 0.2284 | 0.1443 | 0.1769 | 22.05 | 15.71% | 0.0 / 2.0 | 1637 |
| CUSUM | 0.0454 | 0.2567 | 0.0771 | 20.71 | 20.85% | 0.0 / 2.0 | 1537 |
| Selected ML | 0.1087 | 0.4910 | 0.1780 | 81.38 | 50.72% | 0.0 / 2.0 | 957 |

## Forecasts on unmodified test flights

| Horizon (s) | Cylinder | Grey-box MAE/RMSE (°F) | Persistence MAE/RMSE (°F) | Grey-box R² |
|---:|---:|---:|---:|---:|
| 1 | 1 | 0.141 / 0.200 | 0.146 / 0.230 | 1.0000 |
| 1 | 2 | 0.141 / 0.199 | 0.148 / 0.234 | 0.9999 |
| 1 | 3 | 0.134 / 0.193 | 0.138 / 0.222 | 1.0000 |
| 1 | 4 | 0.137 / 0.199 | 0.145 / 0.233 | 1.0000 |
| 5 | 1 | 0.670 / 0.943 | 0.712 / 1.104 | 0.9991 |
| 5 | 2 | 0.667 / 0.943 | 0.722 / 1.127 | 0.9988 |
| 5 | 3 | 0.628 / 0.877 | 0.668 / 1.033 | 0.9991 |
| 5 | 4 | 0.647 / 0.943 | 0.705 / 1.123 | 0.9990 |
| 30 | 1 | 3.799 / 5.297 | 4.131 / 6.376 | 0.9696 |
| 30 | 2 | 3.786 / 5.314 | 4.184 / 6.505 | 0.9616 |
| 30 | 3 | 3.577 / 4.936 | 3.869 / 5.942 | 0.9724 |
| 30 | 4 | 3.695 / 5.343 | 4.093 / 6.486 | 0.9664 |

## Provenance and injection audit

84 training, 16 validation and 20 test source flights. Each includes the baseline and three verified injected variants. Counts per class before and after shared eligibility are in metrics.json.

| Variant | Flights | Label event count | Duration min / median / max (s) | Changed in labelled intervals |
|---|---:|---:|---:|---|
| throttle | 120 | 11382 | 2 / 4 / 19 | E1 RPM, E1 FFlow, E1 CHT1, E1 CHT2, E1 CHT3, E1 CHT4 |
| thermal_rise | 120 | 382 | 31 / 45.5 / 60 | E1 CHT1, E1 CHT2, E1 CHT3, E1 CHT4 |
| thermal_drop | 120 | 381 | 31 / 44 / 108 | E1 CHT1, E1 CHT2, E1 CHT3, E1 CHT4 |

Both rising and falling thermal injection families occur in the release. Per-flight signed deltas, rounding-grid rates, paired boundary jumps, changed off-label values and missingness mismatches are saved in dataset_audit.json. Injector-specific jumps or noise may be predictive even after uniform rounding.

Representative replay · C172R/cleaned_0030_filled. The selection uses flight length and event order. Raw faults are synthetic and score transfer to real engine faults is unverified.

Thermal recall differed sharply by injection family, at **97.3%** for rises and **9.2%** for drops.

See [release audit](release_audit.md) for metadata disagreements, matched sensor changes, residuals by class, and binary results for all nine classifiers.
