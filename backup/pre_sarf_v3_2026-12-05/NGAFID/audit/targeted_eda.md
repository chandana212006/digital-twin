# AERO-TWIN Phase 2 Â· Targeted exploratory analysis

## 1. Executive summary

The extraction reconciled **1,024 flights and 4,373,311 observations** with the released header. **0 of 24** raw-channel median contrasts had nominal intervals excluding zero (largest such contrasts: none). The largest exploratory temporal shift was CHT/EGT `cht2_rolling60_sd_median`, delta +0.41 [+0.21, +0.61], 54 before and 40 after. This could reflect different operating trajectories or thermal behaviour. Positive Î” means the earlier cohort tends to have higher values.

- **Idle/RPM** Â· RPM Î” -0.05 (-0.20 to 0.09, nominal 95% CI).
- **Overspeed/propeller** Â· RPM Î” 0.01 (-0.13 to 0.15, nominal 95% CI).
- **CHT/EGT** Â· CHT1 Î” -0.02 (-0.22 to 0.19, nominal 95% CI).
- **Oil leak/pressure** Â· OIL Î” -0.09 (-0.30 to 0.14, nominal 95% CI).

The available evidence supports cohort comparisons. Maintenance status, missing channel coverage, flight duration, operating regimes and inaccessible aircraft/event groups limit the inference to these cohorts. Generalizable fault identification and MALE UAV transfer remain unverified.

## 2. Data extraction verification

`_metadata` exposed 401 row groups and recorded 112,239,320 release rows. Master Index range pruning was available. The scanner opened 19 of 401 partitions. Candidate row groups after range pruning: 19. Exact flight-ID predicates, column projection and 65,536-row batches constrained decoding. The cache stores Zstandard-compressed rows ordered by Master Index and timestep, one flight per row group. Stable sorting preserves rows tied on timestep. Only the four authorized categories were extracted. All expected category counts matched the local header and every extracted flight matched its header length. The Arrow cache preserves source nulls and IEEE NaNs separately. [Zenodo v1](https://zenodo.org/records/6624956), [repository join and ordering](https://github.com/hyang0129/NGAFIDDATASET#data-structure), [PyArrow filters](https://arrow.apache.org/docs/python/generated/pyarrow.parquet.read_table.html), [PyArrow scanner](https://arrow.apache.org/docs/python/generated/pyarrow.dataset.Scanner.html)

| Exact label | Flights | Before | Same | After | Rows | Median span (s) | Min span (s) | Max span (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| engine idle/rpm issue | 378 | 150 | 101 | 127 | 1,628,450 | 4,818 | 13 | 16,697 |
| engine/propeller overspeed or damage | 363 | 137 | 93 | 133 | 1,714,545 | 5,096 | 13 | 16,714 |
| cylinder head/exhaust gas temperature issue | 153 | 71 | 32 | 50 | 541,352 | 4,386 | 13 | 10,798 |
| oil leak/pressure issue | 130 | 53 | 22 | 55 | 488,964 | 4,658 | 11 | 11,792 |

## 3. Data quality findings

- Duplicate cached rows: **0**. Repeated flight/timestep keys: **0**. Missing timestep positions inside observed spans: **0**. Flights with nonzero initial timestep: **0**. Before sorting, **379** flights had **915,852** backward transitions. Relative timestep spans use nominal 1 Hz. Absolute clock gaps cannot be verified.
- Exact full six-channel trace groups: **0**. Exact anchored segment pairs: **0**, including **0** across phases and **0** across categories. Full fingerprints cover the six channels and relative timestep changes. The segment search hashes 120 consecutive seconds from content anchors, requires at least three finite channels at the anchor and 20 distinct RPM values in the segment, and can detect identical shifted excerpts. This limited check misses near-duplicates, non-anchored overlaps and related but nonidentical flights. Identity leakage remains possible.
- RPM = 0 is an engine-off proxy. Negative readings at positive RPM and extreme tails are quality flags. Negative CHT can also reflect units and cold conditions. The release lacks verified CHT/oil-pressure units, calibration and applicable recorder limits, so flags cannot establish physical invalidity. The run preserves all readings.
- Interior nonfinite values describe dropouts between the first and last finite readings. Longest nonfinite runs are counted in consecutive stored rows. All-missing flights are visible in coverage and are excluded from that channelâ€™s flight summaries.

| Category | 0 CHT | 1 CHT | 2 CHT | 3 CHT | 4 CHT | Median share with all 4 (%) | Median zero-RPM share (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Idle/RPM | 0 | 0 | 0 | 0 | 378 | 100.0 | 0.0 |
| Overspeed/propeller | 28 | 20 | 0 | 0 | 315 | 100.0 | 0.0 |
| CHT/EGT | 0 | 16 | 0 | 0 | 137 | 100.0 | 0.0 |
| Oil leak/pressure | 0 | 11 | 0 | 1 | 118 | 100.0 | 0.0 |

## 4. Statistical findings

Pooled summaries below describe the raw finite observations, weighted by recording length. The JSON includes exact P01/P05/P25/P50/P75/P95/P99 and separate null, NaN and infinity counts. Flight-level Parquet includes finite min/max and distribution summaries, operating proxies, rates, trends, rolling statistics and coverage. CHT and oil pressure are in unverified native units. RPM is in rev/min.

| Category | Channel | Missing % | Min | Max | Mean | Median | SD | P01 | P99 | Negative | Negative at RPM=0 | Negative at RPM>0 | Inf | Zero | Longest nonfinite run | Interior nonfinite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Idle/RPM | E1 RPM | 0.01 | 0.00 | 2,800.80 | 1,928.27 | 2,263.60 | 647.49 | 662.60 | 2,596.50 | 0 | 0 | 0 | 0 | 9,241 | 4 | 2 |
| Idle/RPM | E1 CHT1 | 0.01 | 2.00 | 423.77 | 298.26 | 306.28 | 50.58 | 108.15 | 383.46 | 0 | 0 | 0 | 0 | 0 | 4 | 2 |
| Idle/RPM | E1 CHT2 | 0.01 | 2.00 | 443.19 | 297.30 | 304.45 | 51.59 | 105.92 | 390.61 | 0 | 0 | 0 | 0 | 0 | 4 | 2 |
| Idle/RPM | E1 CHT3 | 0.01 | 2.00 | 429.00 | 305.43 | 313.60 | 48.67 | 112.45 | 382.84 | 0 | 0 | 0 | 0 | 0 | 4 | 2 |
| Idle/RPM | E1 CHT4 | 0.01 | 23.30 | 454.91 | 314.41 | 321.67 | 54.04 | 109.82 | 405.01 | 0 | 0 | 0 | 0 | 0 | 4 | 3 |
| Idle/RPM | E1 OilP | 0.01 | -2.79 | 97.86 | 65.80 | 68.74 | 8.62 | 47.67 | 76.20 | 2,146 | 2,143 | 0 | 0 | 5 | 4 | 3 |
| Overspeed/propeller | E1 RPM | 0.02 | 0.00 | 2,874.40 | 1,925.04 | 2,269.40 | 676.81 | 0.00 | 2,641.30 | 0 | 0 | 0 | 0 | 28,567 | 8 | 35 |
| Overspeed/propeller | E1 CHT1 | 8.04 | 2.00 | 428.02 | 295.55 | 302.61 | 54.90 | 57.67 | 385.84 | 0 | 0 | 0 | 0 | 0 | 10,249 | 5 |
| Overspeed/propeller | E1 CHT2 | 11.36 | 2.00 | 449.82 | 292.56 | 297.79 | 50.11 | 115.75 | 390.65 | 0 | 0 | 0 | 0 | 0 | 13,787 | 0 |
| Overspeed/propeller | E1 CHT3 | 11.37 | -73.95 | 443.39 | 304.97 | 310.23 | 49.98 | 120.69 | 394.82 | 291 | 0 | 291 | 0 | 0 | 13,787 | 33 |
| Overspeed/propeller | E1 CHT4 | 11.36 | 21.17 | 455.33 | 310.67 | 315.04 | 50.07 | 125.93 | 402.18 | 0 | 0 | 0 | 0 | 0 | 13,787 | 0 |
| Overspeed/propeller | E1 OilP | 0.02 | -1.02 | 92.40 | 65.40 | 68.39 | 11.03 | 0.89 | 81.85 | 5,544 | 5,541 | 2 | 0 | 12 | 9 | 50 |
| CHT/EGT | E1 RPM | 0.01 | 0.00 | 2,755.70 | 1,904.54 | 2,237.10 | 663.08 | 640.09 | 2,660.00 | 0 | 0 | 0 | 0 | 4,721 | 1 | 0 |
| CHT/EGT | E1 CHT1 | 0.64 | -219.64 | 432.69 | 280.12 | 286.43 | 55.46 | 65.94 | 383.43 | 570 | 0 | 570 | 0 | 0 | 310 | 3,000 |
| CHT/EGT | E1 CHT2 | 13.44 | 32.37 | 460.24 | 276.53 | 281.57 | 50.24 | 72.99 | 369.42 | 0 | 0 | 0 | 0 | 0 | 6,275 | 0 |
| CHT/EGT | E1 CHT3 | 13.44 | 2.00 | 426.66 | 282.12 | 289.20 | 48.98 | 72.12 | 364.03 | 0 | 0 | 0 | 0 | 0 | 6,275 | 0 |
| CHT/EGT | E1 CHT4 | 13.44 | 29.25 | 424.00 | 291.09 | 297.33 | 51.38 | 72.79 | 380.66 | 0 | 0 | 0 | 0 | 0 | 6,275 | 0 |
| CHT/EGT | E1 OilP | 0.01 | -0.68 | 88.49 | 66.25 | 68.40 | 9.67 | 48.79 | 81.50 | 737 | 733 | 4 | 0 | 495 | 1 | 0 |
| Oil leak/pressure | E1 RPM | 0.01 | 0.00 | 2,806.40 | 1,868.40 | 2,203.80 | 688.56 | 0.00 | 2,601.80 | 0 | 0 | 0 | 0 | 11,414 | 1 | 0 |
| Oil leak/pressure | E1 CHT1 | 0.14 | -304.44 | 545.51 | 291.22 | 298.80 | 58.78 | 70.07 | 393.60 | 8 | 0 | 8 | 0 | 0 | 279 | 69 |
| Oil leak/pressure | E1 CHT2 | 3.19 | 26.94 | 434.12 | 296.06 | 299.37 | 49.85 | 137.79 | 399.19 | 0 | 0 | 0 | 0 | 0 | 9,788 | 0 |
| Oil leak/pressure | E1 CHT3 | 3.19 | 20.98 | 423.44 | 296.90 | 297.90 | 50.05 | 135.62 | 391.83 | 0 | 0 | 0 | 0 | 0 | 9,788 | 0 |
| Oil leak/pressure | E1 CHT4 | 3.19 | 26.59 | 443.77 | 308.92 | 312.05 | 51.10 | 141.52 | 405.99 | 0 | 0 | 0 | 0 | 0 | 9,788 | 0 |
| Oil leak/pressure | E1 OilP | 0.01 | -0.52 | 95.43 | 63.79 | 67.03 | 11.92 | 0.68 | 76.02 | 578 | 577 | 0 | 0 | 1 | 1 | 0 |

60-sample rolling summaries require a contiguous timestep sequence and 60 finite readings. Rates use adjacent samples exactly one nominal second apart. The OLS slope is over within-flight time and reflects operating trajectory as well as any sensor drift. Persistent upper excursions count consecutive rolling averages above that flight's raw P95. They are descriptive and do not establish a fault envelope.

| Category | Temporal statistic (native units) | Before median (n) | Same median (n) | After median (n) |
| --- | --- | --- | --- | --- |
| Idle/RPM | rpm_abs_change_p95 | 34.98 (150) | 42.84 (101) | 37.05 (127) |
| Idle/RPM | cht1_abs_change_p95 | 0.68 (150) | 0.74 (101) | 0.71 (127) |
| Idle/RPM | oil_abs_change_p95 | 0.79 (150) | 0.88 (101) | 0.79 (127) |
| Idle/RPM | cht1_ols_slope_per_min | 0.24 (138) | 0.39 (96) | 0.25 (116) |
| Idle/RPM | cht1_rolling60_mean_median | 301.33 (134) | 304.09 (94) | 304.37 (115) |
| Idle/RPM | cht1_rolling60_sd_median | 2.27 (134) | 2.59 (94) | 2.37 (115) |
| Idle/RPM | cht1_persistent_upper_run_rows | 171.00 (134) | 155.00 (95) | 189.00 (115) |
| Overspeed/propeller | rpm_abs_change_p95 | 35.69 (137) | 38.80 (93) | 36.50 (133) |
| Overspeed/propeller | cht1_abs_change_p95 | 0.69 (127) | 0.70 (85) | 0.72 (123) |
| Overspeed/propeller | oil_abs_change_p95 | 0.85 (137) | 0.83 (93) | 0.79 (133) |
| Overspeed/propeller | cht1_ols_slope_per_min | 0.09 (125) | 0.19 (79) | 0.12 (120) |
| Overspeed/propeller | cht1_rolling60_mean_median | 302.33 (119) | 302.36 (78) | 292.91 (119) |
| Overspeed/propeller | cht1_rolling60_sd_median | 2.36 (119) | 2.42 (78) | 2.27 (119) |
| Overspeed/propeller | cht1_persistent_upper_run_rows | 171.00 (119) | 182.50 (78) | 188.00 (119) |
| CHT/EGT | rpm_abs_change_p95 | 45.34 (71) | 52.78 (32) | 40.33 (50) |
| CHT/EGT | cht1_abs_change_p95 | 0.80 (71) | 0.79 (32) | 0.73 (50) |
| CHT/EGT | oil_abs_change_p95 | 0.87 (71) | 0.71 (32) | 0.65 (50) |
| CHT/EGT | cht1_ols_slope_per_min | 0.39 (64) | 1.82 (31) | 0.17 (45) |
| CHT/EGT | cht1_rolling60_mean_median | 282.47 (64) | 265.51 (29) | 280.43 (45) |
| CHT/EGT | cht1_rolling60_sd_median | 3.26 (64) | 4.94 (29) | 2.41 (45) |
| CHT/EGT | cht1_persistent_upper_run_rows | 158.50 (64) | 0.00 (29) | 162.00 (45) |
| Oil leak/pressure | rpm_abs_change_p95 | 33.50 (53) | 28.70 (22) | 30.82 (55) |
| Oil leak/pressure | cht1_abs_change_p95 | 0.69 (52) | 0.73 (22) | 0.66 (55) |
| Oil leak/pressure | oil_abs_change_p95 | 0.57 (53) | 0.55 (22) | 0.60 (55) |
| Oil leak/pressure | cht1_ols_slope_per_min | 0.16 (45) | 19.92 (19) | 0.17 (49) |
| Oil leak/pressure | cht1_rolling60_mean_median | 300.84 (42) | 231.50 (19) | 292.96 (49) |
| Oil leak/pressure | cht1_rolling60_sd_median | 2.17 (42) | 6.48 (19) | 1.89 (49) |
| Oil leak/pressure | cht1_persistent_upper_run_rows | 151.00 (43) | 0.00 (19) | 183.00 (49) |

## 5. Sensor relationships

Pearson correlations use at least 30 finite paired samples with variation in both channels. The analysis summarizes one correlation per flight. Lagged analysis compares first differences in RPM with future first differences in CHT1, with no timestep gap allowed between the two differences. This can identify co-movement at the tested lags. Environmental and operating changes limit interpretation as a physical thermal time constant.

| Category | Relationship / CHT representation | Flights | Median | P25 | P75 |
| --- | --- | --- | --- | --- | --- |
| Idle/RPM | corr_rpm_cht1 | 326 | 0.63 | 0.50 | 0.71 |
| Idle/RPM | corr_rpm_oil | 326 | 0.97 | 0.95 | 0.98 |
| Idle/RPM | corr_cht_mean_oil | 348 | 0.45 | 0.30 | 0.55 |
| Idle/RPM | cht1_minus_cht2_median | 350 | -0.11 | -6.71 | 8.14 |
| Idle/RPM | cht_complete_mean_median | 350 | 308.55 | 275.52 | 324.07 |
| Idle/RPM | cht_complete_max_median | 350 | 321.65 | 286.66 | 338.54 |
| Idle/RPM | cht_complete_spread_median | 350 | 23.51 | 17.24 | 31.95 |
| Idle/RPM | cht_observed_mean_median | 350 | 308.55 | 275.52 | 324.07 |
| Idle/RPM | lag_cht1_delta_0s | 326 | -0.05 | -0.07 | -0.03 |
| Idle/RPM | lag_cht1_delta_10s | 326 | 0.03 | 0.00 | 0.06 |
| Idle/RPM | lag_cht1_delta_30s | 326 | 0.11 | 0.09 | 0.13 |
| Idle/RPM | lag_cht1_delta_60s | 324 | 0.10 | 0.08 | 0.12 |
| Overspeed/propeller | corr_rpm_cht1 | 295 | 0.60 | 0.50 | 0.71 |
| Overspeed/propeller | corr_rpm_oil | 320 | 0.97 | 0.96 | 0.98 |
| Overspeed/propeller | corr_cht_mean_oil | 304 | 0.45 | 0.32 | 0.56 |
| Overspeed/propeller | cht1_minus_cht2_median | 304 | 5.28 | -2.58 | 13.66 |
| Overspeed/propeller | cht_complete_mean_median | 304 | 303.56 | 277.23 | 321.60 |
| Overspeed/propeller | cht_complete_max_median | 304 | 316.98 | 291.74 | 335.30 |
| Overspeed/propeller | cht_complete_spread_median | 304 | 23.92 | 19.59 | 29.63 |
| Overspeed/propeller | cht_observed_mean_median | 324 | 302.00 | 274.11 | 320.57 |
| Overspeed/propeller | lag_cht1_delta_0s | 295 | -0.05 | -0.07 | -0.03 |
| Overspeed/propeller | lag_cht1_delta_10s | 295 | 0.03 | -0.00 | 0.06 |
| Overspeed/propeller | lag_cht1_delta_30s | 295 | 0.11 | 0.09 | 0.13 |
| Overspeed/propeller | lag_cht1_delta_60s | 293 | 0.10 | 0.08 | 0.11 |
| CHT/EGT | corr_rpm_cht1 | 134 | 0.58 | 0.34 | 0.70 |
| CHT/EGT | corr_rpm_oil | 134 | 0.97 | 0.94 | 0.98 |
| CHT/EGT | corr_cht_mean_oil | 124 | 0.41 | 0.07 | 0.52 |
| CHT/EGT | cht1_minus_cht2_median | 124 | 0.18 | -7.16 | 6.32 |
| CHT/EGT | cht_complete_mean_median | 124 | 278.48 | 248.30 | 297.52 |
| CHT/EGT | cht_complete_max_median | 124 | 293.38 | 265.19 | 310.31 |
| CHT/EGT | cht_complete_spread_median | 124 | 23.80 | 16.34 | 27.69 |
| CHT/EGT | cht_observed_mean_median | 140 | 281.87 | 250.74 | 301.99 |
| CHT/EGT | lag_cht1_delta_0s | 134 | -0.04 | -0.07 | -0.02 |
| CHT/EGT | lag_cht1_delta_10s | 134 | 0.04 | 0.00 | 0.07 |
| CHT/EGT | lag_cht1_delta_30s | 132 | 0.10 | 0.08 | 0.13 |
| CHT/EGT | lag_cht1_delta_60s | 132 | 0.09 | 0.06 | 0.12 |
| Oil leak/pressure | corr_rpm_cht1 | 98 | 0.66 | 0.56 | 0.74 |
| Oil leak/pressure | corr_rpm_oil | 100 | 0.97 | 0.94 | 0.98 |
| Oil leak/pressure | corr_cht_mean_oil | 106 | 0.45 | 0.26 | 0.56 |
| Oil leak/pressure | cht1_minus_cht2_median | 107 | -1.24 | -4.44 | 1.54 |
| Oil leak/pressure | cht_complete_mean_median | 107 | 295.08 | 269.28 | 320.03 |
| Oil leak/pressure | cht_complete_max_median | 107 | 304.86 | 281.43 | 335.20 |
| Oil leak/pressure | cht_complete_spread_median | 107 | 19.64 | 15.75 | 26.84 |
| Oil leak/pressure | cht_observed_mean_median | 115 | 292.52 | 256.74 | 319.05 |
| Oil leak/pressure | lag_cht1_delta_0s | 98 | -0.05 | -0.07 | -0.03 |
| Oil leak/pressure | lag_cht1_delta_10s | 98 | 0.05 | 0.04 | 0.07 |
| Oil leak/pressure | lag_cht1_delta_30s | 97 | 0.12 | 0.10 | 0.13 |
| Oil leak/pressure | lag_cht1_delta_60s | 97 | 0.09 | 0.07 | 0.11 |

Cylinder-specific values retain location. Complete-case mean and maximum summarize thermal level, while maxâˆ’min measures imbalance. The observed-channel mean can mix different cylinders when coverage changes. Complete-case summaries have smaller denominators, shown above. Pairwise cylinder differences are provided for all six pairs in the flight-level file. No representation was finalized.

## 6. Maintenance-category comparisons

Each observation in these comparisons is one flight summary. Cliffâ€™s Î” is the probability a randomly drawn before-flight summary exceeds an after-flight summary minus the reverse probability, with ties contributing zero. Nominal 95% percentile intervals use 750 independent-flight bootstrap replicates (seed 20261205), requiring at least 5 flights per group. There is no multiplicity correction. Unknown event and aircraft grouping can make intervals too narrow. A nominal interval excluding zero is exploratory evidence of a cohort shift, with fault identification and causality still unverified.

RPM proxies were defined as zero, low (0â€“1,200 exclusive), mid (1,200â€“2,199) and high (â‰¥2,200 rev/min). An adjacent change â‰¥100 rev/min in one nominal second marks a transient. Stratified medians require at least 30 finite samples. Steady-high comparisons exclude flagged transient rows. Stratification changes which flights contribute and can only partially address operating confounding. Compare sample sizes and contrast changes directly below. Additional regime and variability contrasts are in the JSON.

The sensitivity table compares label-aligned signals. It holds the contributing flights fixed between the last two columns and separately restricts flight duration. Entries are Cliff Î” and before/after sample sizes. Effect changes indicate sensitivity to what parts of the trace are included. Aircraft, measured engine load and weather remain unobserved in these comparisons.

| Category | Full cohort | 30â€“90 min flights | High-RPM-eligible flights, all samples | Same flights, high RPM only |
| --- | --- | --- | --- | --- |
| Idle/RPM | -0.05 (150/127) | -0.08 (54/52) | 0.02 (116/108) | -0.12 (116/108) |
| Overspeed/propeller | 0.01 (137/133) | 0.05 (54/49) | 0.00 (114/108) | 0.05 (114/108) |
| CHT/EGT | -0.02 (71/50) | 0.28 (23/23) | 0.15 (52/43) | 0.18 (52/43) |
| Oil leak/pressure | -0.09 (53/55) | 0.07 (17/21) | -0.08 (39/43) | -0.09 (39/43) |

| Category | Metric | Before median (n) | Same median (n) | After median (n) | Cliff Î” | Nominal 95% CI |
| --- | --- | --- | --- | --- | --- | --- |
| Idle/RPM | rpm_median | 2,112.17 (150) | 1,999.20 (101) | 2,161.60 (127) | -0.05 | [-0.20, 0.09] |
| Idle/RPM | cht1_median | 293.88 (150) | 301.95 (101) | 302.74 (127) | -0.11 | [-0.23, 0.03] |
| Idle/RPM | cht2_median | 292.91 (150) | 297.43 (101) | 302.25 (127) | -0.10 | [-0.24, 0.02] |
| Idle/RPM | cht3_median | 304.28 (150) | 306.45 (101) | 309.74 (127) | -0.10 | [-0.24, 0.03] |
| Idle/RPM | cht4_median | 310.21 (150) | 320.95 (101) | 317.77 (127) | -0.08 | [-0.22, 0.05] |
| Idle/RPM | oil_median | 67.63 (150) | 67.06 (101) | 68.43 (127) | -0.12 | [-0.25, 0.02] |
| Idle/RPM | span_s | 4,767.50 (150) | 4,137.00 (101) | 5,258.00 (127) | -0.08 | [-0.20, 0.06] |
| Idle/RPM | rpm_off_fraction | 0.00 (150) | 0.00 (101) | 0.00 (127) | 0.01 | [-0.08, 0.09] |
| Idle/RPM | rpm_low_fraction | 0.25 (150) | 0.27 (101) | 0.23 (127) | 0.04 | [-0.09, 0.19] |
| Idle/RPM | rpm_high_fraction | 0.45 (150) | 0.42 (101) | 0.47 (127) | -0.05 | [-0.18, 0.08] |
| Idle/RPM | rpm_transient_fraction | 0.02 (150) | 0.02 (101) | 0.02 (127) | 0.02 | [-0.11, 0.15] |
| Idle/RPM | rpm_running_steady_median | 2,232.53 (128) | 2,200.35 (89) | 2,228.00 (109) | -0.06 | [-0.22, 0.09] |
| Idle/RPM | cht1_high_steady_median | 321.02 (116) | 325.31 (76) | 325.56 (108) | -0.07 | [-0.23, 0.07] |
| Idle/RPM | oil_high_steady_median | 71.20 (116) | 71.05 (76) | 71.49 (108) | -0.14 | [-0.28, 0.01] |
| Idle/RPM | cht_high_mean_median | 329.82 (116) | 328.39 (76) | 331.24 (108) | -0.07 | [-0.21, 0.07] |
| Overspeed/propeller | rpm_median | 2,169.90 (137) | 2,196.80 (93) | 2,167.20 (133) | 0.01 | [-0.13, 0.15] |
| Overspeed/propeller | cht1_median | 298.51 (127) | 299.12 (85) | 292.30 (123) | 0.07 | [-0.07, 0.20] |
| Overspeed/propeller | cht2_median | 295.77 (114) | 294.73 (83) | 292.06 (118) | 0.11 | [-0.03, 0.25] |
| Overspeed/propeller | cht3_median | 308.61 (114) | 307.50 (83) | 302.26 (118) | 0.10 | [-0.05, 0.26] |
| Overspeed/propeller | cht4_median | 312.50 (114) | 314.69 (83) | 307.26 (118) | 0.13 | [-0.02, 0.27] |
| Overspeed/propeller | oil_median | 67.73 (137) | 67.96 (93) | 68.19 (133) | -0.01 | [-0.15, 0.12] |
| Overspeed/propeller | span_s | 5,083.00 (137) | 5,065.00 (93) | 5,195.00 (133) | 0.01 | [-0.13, 0.15] |
| Overspeed/propeller | rpm_off_fraction | 0.00 (137) | 0.00 (93) | 0.00 (133) | 0.04 | [-0.04, 0.13] |
| Overspeed/propeller | rpm_low_fraction | 0.23 (137) | 0.24 (93) | 0.24 (133) | -0.08 | [-0.21, 0.06] |
| Overspeed/propeller | rpm_high_fraction | 0.47 (137) | 0.50 (93) | 0.48 (133) | 0.02 | [-0.13, 0.17] |
| Overspeed/propeller | rpm_transient_fraction | 0.01 (137) | 0.02 (93) | 0.02 (133) | -0.02 | [-0.16, 0.13] |
| Overspeed/propeller | rpm_running_steady_median | 2,238.55 (117) | 2,238.40 (85) | 2,213.60 (117) | 0.04 | [-0.12, 0.18] |
| Overspeed/propeller | cht1_high_steady_median | 318.07 (105) | 324.90 (74) | 317.04 (100) | 0.06 | [-0.10, 0.21] |
| Overspeed/propeller | oil_high_steady_median | 71.19 (114) | 70.58 (82) | 71.22 (108) | 0.03 | [-0.12, 0.18] |
| Overspeed/propeller | cht_high_mean_median | 321.55 (99) | 324.77 (72) | 320.20 (99) | 0.09 | [-0.06, 0.26] |
| CHT/EGT | rpm_median | 2,075.90 (71) | 1,506.60 (32) | 2,090.32 (50) | -0.07 | [-0.29, 0.14] |
| CHT/EGT | cht1_median | 276.75 (71) | 260.85 (32) | 277.01 (50) | -0.02 | [-0.22, 0.19] |
| CHT/EGT | cht2_median | 279.10 (62) | 255.24 (30) | 269.31 (45) | 0.09 | [-0.12, 0.31] |
| CHT/EGT | cht3_median | 283.39 (62) | 255.91 (30) | 281.38 (45) | -0.06 | [-0.27, 0.18] |
| CHT/EGT | cht4_median | 286.30 (62) | 262.60 (30) | 293.76 (45) | -0.05 | [-0.27, 0.17] |
| CHT/EGT | oil_median | 67.12 (71) | 67.81 (32) | 68.49 (50) | -0.03 | [-0.24, 0.16] |
| CHT/EGT | span_s | 4,534.00 (71) | 534.50 (32) | 4,832.50 (50) | -0.20 | [-0.41, 0.01] |
| CHT/EGT | rpm_off_fraction | 0.00 (71) | 0.00 (32) | 0.00 (50) | 0.03 | [-0.10, 0.16] |
| CHT/EGT | rpm_low_fraction | 0.25 (71) | 0.24 (32) | 0.25 (50) | 0.06 | [-0.15, 0.28] |
| CHT/EGT | rpm_high_fraction | 0.44 (71) | 0.10 (32) | 0.45 (50) | -0.12 | [-0.33, 0.08] |
| CHT/EGT | rpm_transient_fraction | 0.02 (71) | 0.03 (32) | 0.02 (50) | 0.24 | [0.03, 0.44] |
| CHT/EGT | rpm_running_steady_median | 2,148.12 (62) | 1,793.65 (27) | 2,221.50 (44) | -0.09 | [-0.31, 0.13] |
| CHT/EGT | cht1_high_steady_median | 308.15 (52) | 288.38 (18) | 296.07 (43) | 0.18 | [-0.05, 0.41] |
| CHT/EGT | oil_high_steady_median | 71.91 (53) | 72.41 (18) | 72.09 (43) | -0.02 | [-0.24, 0.21] |
| CHT/EGT | cht_high_mean_median | 306.96 (43) | 289.26 (17) | 299.43 (38) | 0.14 | [-0.10, 0.40] |
| Oil leak/pressure | rpm_median | 2,013.40 (53) | 1,013.23 (22) | 2,078.00 (55) | -0.09 | [-0.29, 0.12] |
| Oil leak/pressure | cht1_median | 296.34 (52) | 223.50 (22) | 288.04 (55) | 0.10 | [-0.10, 0.30] |
| Oil leak/pressure | cht2_median | 291.52 (48) | 214.47 (21) | 298.00 (50) | -0.11 | [-0.32, 0.15] |
| Oil leak/pressure | cht3_median | 289.30 (48) | 212.75 (21) | 296.61 (50) | -0.08 | [-0.33, 0.15] |
| Oil leak/pressure | cht4_median | 300.75 (48) | 213.58 (21) | 301.81 (50) | -0.09 | [-0.31, 0.16] |
| Oil leak/pressure | oil_median | 65.44 (53) | 60.53 (22) | 66.06 (55) | -0.09 | [-0.30, 0.14] |
| Oil leak/pressure | span_s | 4,651.00 (53) | 363.00 (22) | 5,226.00 (55) | -0.18 | [-0.39, 0.03] |
| Oil leak/pressure | rpm_off_fraction | 0.00 (53) | 0.00 (22) | 0.00 (55) | 0.02 | [-0.13, 0.17] |
| Oil leak/pressure | rpm_low_fraction | 0.24 (53) | 0.27 (22) | 0.23 (55) | 0.06 | [-0.15, 0.27] |
| Oil leak/pressure | rpm_high_fraction | 0.42 (53) | 0.04 (22) | 0.44 (55) | -0.06 | [-0.28, 0.15] |
| Oil leak/pressure | rpm_transient_fraction | 0.01 (53) | 0.01 (22) | 0.01 (55) | 0.10 | [-0.14, 0.31] |
| Oil leak/pressure | rpm_running_steady_median | 2,190.60 (41) | 1,264.55 (15) | 2,206.93 (44) | -0.11 | [-0.35, 0.13] |
| Oil leak/pressure | cht1_high_steady_median | 317.36 (39) | 305.05 (9) | 309.69 (43) | 0.09 | [-0.16, 0.33] |
| Oil leak/pressure | oil_high_steady_median | 69.58 (39) | 73.30 (9) | 69.88 (43) | -0.09 | [-0.32, 0.14] |
| Oil leak/pressure | cht_high_mean_median | 318.92 (37) | 310.76 (9) | 313.70 (43) | 0.02 | [-0.24, 0.27] |

## 7. Scientific evidence and references

- The release documents Cessna 172 flight-school records, nominal 1 Hz sampling, channel names, and maintenance-relative labels. Table 1 verifies rotations/min for engine speed but specifies no CHT or oil-pressure units. A separate NTSB recorder report documents channels with these names in Â°F and psi for a different aircraft recording. Without source-recorder provenance or release unit metadata, those units remain hypotheses for this release. [Yang and Desell, Â§Â§3.1 and 3.5â€“3.7](https://arxiv.org/html/2210.07317#S3), [NTSB recorder report](https://data.ntsb.gov/Docket/Document/docBLOB?FileExtension=.PDF&FileName=Non-Volatile+Memory+Data+-+Report-Master.PDF&ID=40441018#page=15)
- The official example exposes `cluster` without a verified definition or linkage map. The cohort has 4 distinct per-flight cluster labels/combinations, and 0 flights have more than one cluster value. These observations cannot recover aircraft or event groups. The paper confirms that aircraft serials, calendar dates and maintenance text were removed. [Official Dask example](https://github.com/hyang0129/NGAFIDDATASET/blob/main/NGAFID_DATASET_DASK_EXAMPLE.ipynb), [paper privacy section](https://arxiv.org/html/2210.07317#S3.SS5)
- The full header contains **5,451 baffle-group flights** across **9 exact categories** ({'before': 2245, 'after': 1980, 'same': 1226}). Their labels motivate a cooling-system CHT hypothesis. Header evidence alone cannot establish CHT coverage, temperatures or fault effects. Baffle telemetry was outside the authorized extraction scope.

## 8. ML feasibility assessment

| Objective | Evidence and sufficiency | Missing data and further evidence |
|---|---|---|
| Normal behaviour | Genuine time series, multiple operating regimes and post-maintenance reference flights support exploratory baselines. Cylinder availability varies. | Verified healthy cohorts, aircraft groups and representative UAV operating data are required for transfer. |
| Anomaly detection | Dropout, transient and between-phase differences support exploratory weak-label comparisons. | Sample-level anomaly labels and synchronized operating/ambient context are needed for fault-localization validation. |
| Fault classification | Four categories allow flight-level maintenance proxy contrasts. Effects and their uncertainty vary across sensors and regimes. | Confirmed faults, aircraft/event grouping and independent validation are required to establish classification feasibility beyond this cohort. |
| Degradation monitoring | Relative day and sequence positions describe disconnected snapshots. | Longitudinal engine identity, component exposure and degradation onset/severity are required. |
| Remaining Useful Life | A maintenance proximity proxy can be defined from release metadata. Failure-time RUL evidence is insufficient. | Verified endpoints, component histories and censoring or a justified degradation boundary are required. A validated simulator could support a separate study. |

## 9. Limitations

One flight school and one aircraft family constrain generalization to MALE UAVs. The three allowed physical parameters leave load, cooling airflow, altitude, mixture and environment unobserved. Post-maintenance status does not guarantee health. Same-period records have ambiguous repair timing. Maintenance dates describe intervention timing. The work-order labels cannot localize active faults. Flight bootstrap assumes independence and does not address unobservable clustering or multiple comparisons.

## 10. Unresolved questions

- Can the release publisher supply verified CHT and oil-pressure units and sensor calibrations?
- What generates `cluster`, and can stable aircraft, engine and work-order grouping keys be shared?
- Can operating load, verified healthy segments, fault timing and longitudinal exposure be collected?
- Do baffle-related flights show useful CHT coverage and regime-controlled thermal differences?

## Reproduction and figures

Run `python -B audit/targeted_eda.py`. Runtime **71.7 s** through analysis and plots. Peak memory **936.0 MiB** (working-set high-water mark on Windows when available). Compressed cache **88.6 MiB**. Versions are in the JSON. All plots are in [plots](plots/).

- [Sensor distributions](plots/01_sensor_distributions.png)
- [Maintenance phases](plots/02_maintenance_phases.png)
- [RPM versus CHT1 and oil pressure](plots/03_rpm_relationships.png)
- [Representative traces](plots/04_representative_traces.png)
- [Correlation matrices](plots/05_correlation_matrices.png)
- [Cylinder spread and missingness](plots/06_cylinder_spread_missingness.png)
