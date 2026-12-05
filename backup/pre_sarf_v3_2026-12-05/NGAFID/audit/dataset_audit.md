# AERO-TWIN initial dataset audit

**Scope.** NGAFID Aviation Maintenance Dataset v1, local extracted release. Telemetry audit covers 10 Parquet partitions and measures engine speed, four cylinder head temperature channels and lubrication oil pressure. The inspection leaves source files intact and computes statistics on stored readings, including finite suspect values.

## Dataset structure

Zenodo publishes two compressed archives, `all_flight.tar.gz` (4.3 GB) and `2days.tar.gz` (1.1 GB). These are publisher archive sizes. The table below reports extracted local bytes. [Zenodo release](https://zenodo.org/records/6624956)

| Local directory and type | Files | Bytes | Named files |
| --- | --- | --- | --- |
| `all_flights/all_flights/.csv` | 1 | 1,615,139 | flight_header.csv |
| `all_flights/all_flights/one_parq/(extensionless)` | 2 | 1,328,780 | _common_metadata, _metadata |
| `all_flights/all_flights/one_parq/.parquet` | 401 | 5,961,110,387 | `part.0.parquet` through `part.400.parquet` |
| `2days/2days/.pkl` | 1 | 2,905,792,336 | flight_data.pkl |
| `2days/2days/.csv` | 2 | 701,767 | flight_header.csv, stats.csv |

**Extracted total:** 407 files, 8,870,548,409 bytes (8.871 GB).

The full release joins `all_flights/all_flights/flight_header.csv` to `all_flights/all_flights/one_parq/part.*.parquet` on `Master Index`. The two extensionless Parquet metadata sidecars carry schema and partition metadata. The benchmark release stores its own header, a flight-keyed NumPy array dictionary in `flight_data.pkl` and channel extrema in `stats.csv`. Its flights overlap the full release and are counted separately throughout this report. The official loader applies scaling in its TensorFlow pipeline. The audit reads benchmark arrays as stored. [Official repository](https://github.com/hyang0129/NGAFIDDATASET#data-structure), [benchmark loader](https://github.com/hyang0129/NGAFIDDATASET/blob/main/ngafiddataset/dataset/dataset.py)

## Schema and time

| Signal | Exact field | Verified unit |
|---|---|---|
| Engine speed | `E1 RPM` | Revolutions per minute |
| Cylinder head temperature | `E1 CHT1`, `E1 CHT2`, `E1 CHT3`, `E1 CHT4` | Unspecified |
| Lubrication oil pressure | `E1 OilP` | Unspecified |

The raw schema declares all 6 target columns as doubles. Fahrenheit and psi are plausible interpretations given the observed magnitudes, pending release-specific unit and recorder confirmation. No conversion was applied. The paper documents 1 sample per second (nominal 1 Hz), 23 recorded sensor channels and Cessna 172 aircraft from one flight school. `timestep` is a zero-based integer sequence index. Absolute sampling times, clock jitter, wall-clock gaps, aircraft serials, flight dates and the original maintenance text are unavailable. The locally populated `cluster` field has no verified identity semantics. `Master Index` identifies a released flight and supplies the documented join. [Paper, §§1.1, 3.1 and 3.5](https://arxiv.org/html/2210.07317#S3), [repository ordering notes](https://github.com/hyang0129/NGAFIDDATASET#data-structure)

**Example records from `part.0.parquet`, in storage order.**

| Master Index | timestep | E1 RPM | E1 CHT1 | E1 CHT2 | E1 CHT3 | E1 CHT4 | E1 OilP | cluster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 3,151 | 2,519.70 | 438.90 | — | — | — | 82.51 | c_28 |
| 1 | 3,150 | 2,519.40 | 439.18 | — | — | — | 82.51 | c_28 |
| 1 | 3,149 | 2,520.30 | 439.44 | — | — | — | 82.51 | c_28 |

The header row for flight 1 gives `before`, `date_diff=-1`, `flight_length=4723` and `intake gasket leak/damage`. The first benchmark array also uses key 1 and has shape 4,723 × 23. Its first row contains RPM 1105.0, CHT1 134.375 and oil pressure 77.0625, with CHT2–4 missing. It stores float16 values. Only this benchmark payload was inspected in the scoped run.

## Dataset statistics

**Telemetry scope.** The first 10 of 401 numbered partitions (`part.0.parquet`–`part.9.parquet`) contain 2,430,938 observations across 655 unique flights. This contiguous slice is not a random sample and all telemetry findings below apply only to these partitions. The scan did not encounter any flights without a matching header or any scanned flight whose row count disagreed with `flight_length`.

**Release metadata.** The full header lists 28,935 unique flights and sums to 112,239,320 expected observations from `flight_length` (31,177.6 nominal sample-hours at 1 Hz). The paper reports 31,177 flight-hours. The benchmark header lists 11,446 flights and 63,153,737 expected observations, with every benchmark ID also in the full header. Aircraft count is unavailable. [Paper, §1.1](https://arxiv.org/html/2210.07317#S1.SS1)

| Duration metric | Min | P05 | Median | Mean | P95 | Max |
|---|---:|---:|---:|---:|---:|---:|
| Scanned flight spans, nominal seconds | 11 | 28.0 | 4,324 | 3,710.4 | 8,877.8 | 27,252 |
| Full header `flight_length`, samples | 12 | 29.0 | 4,402 | 3,879.0 | 9,212.3 | 30,059 |

A span is maximum minus minimum `timestep` at nominal 1 Hz. JSON records each scanned flight’s span and sample count. The sampled data have **0 exact duplicate rows, 0 repeated flight/timestep keys, 0 missing timesteps inside spans and 0 flights starting above zero**. In storage order, 335 flights contain 691,596 backward timestep transitions. This is consistent with the repository’s partition-order documentation. Timesteps are relative indices, so absolute timestamp inconsistencies cannot be measured. [Repository ordering notes](https://github.com/hyang0129/NGAFIDDATASET#data-structure)

**Channel coverage.** 536 flights have all 4 CHT channels observed at least once, 114 have 1 and 5 have none. 2,042,043 observations (84.00%) contain all 6 target channels simultaneously. All sampled flights have one distinct `cluster` value each, which does not establish aircraft identity.

### Target measurements

Exact percentiles use linear interpolation over all finite stored values. Standard deviation is population SD. Parquet nulls and IEEE NaNs are counted separately in JSON. Infinities are excluded from descriptive statistics. Finite negative and zero readings remain in the summaries. Negative oil pressure and extreme CHT readings warrant scrutiny. Zero RPM is compatible with an engine-off period. CHT sign alone cannot establish a measurement error. Physical validity and operating-envelope exceedances require confirmed units, engine and recorder configuration, and appropriate operating-state context.

| Channel | Min | Max | Mean | SD | P01 | P05 | P25 | P50 (median) | P75 | P95 | P99 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 RPM | 0.00 | 2,835.10 | 1,882.39 | 705.90 | 0.00 | 740.80 | 1,151.20 | 2,233.00 | 2,454.90 | 2,560.70 | 2,649.60 |
| E1 CHT1 | 23.00 | 468.95 | 291.76 | 62.60 | 69.78 | 168.15 | 266.85 | 302.05 | 331.78 | 368.43 | 393.76 |
| E1 CHT2 | -144.11 | 560.06 | 292.01 | 54.11 | 70.84 | 197.46 | 267.92 | 299.11 | 326.06 | 362.60 | 388.53 |
| E1 CHT3 | 16.28 | 441.02 | 301.07 | 52.74 | 70.83 | 209.88 | 278.94 | 308.48 | 334.68 | 365.57 | 387.05 |
| E1 CHT4 | 2.00 | 457.72 | 307.35 | 56.21 | 70.90 | 209.17 | 282.82 | 315.01 | 343.82 | 378.94 | 399.72 |
| E1 OilP | -1.10 | 144.44 | 65.13 | 14.06 | 0.39 | 50.57 | 60.30 | 68.51 | 71.88 | 79.27 | 91.65 |

| Channel | Finite | Null + NaN | Missing | Inf | Negative | Zero |
| --- | --- | --- | --- | --- | --- | --- |
| E1 RPM | 2,430,346 | 592 | 0.024% | 0 | 0 | 73,691 |
| E1 CHT1 | 2,418,033 | 12,905 | 0.531% | 0 | 0 | 0 |
| E1 CHT2 | 2,042,068 | 388,870 | 15.997% | 0 | 23 | 0 |
| E1 CHT3 | 2,042,809 | 388,129 | 15.966% | 0 | 0 | 0 |
| E1 CHT4 | 2,042,800 | 388,138 | 15.967% | 0 | 0 | 0 |
| E1 OilP | 2,430,343 | 595 | 0.024% | 0 | 18,270 | 75 |

## Maintenance labels and linkage

The authors linked flights to MaintNet records using aircraft and dates before anonymization. The published extraction describes up to five flights on each side of a maintenance period plus flights during that period. The released header supplies `label`, `hierarchy`, `before_after`, `date_diff`, `flight_length` and `number_flights_before`. The last field is an ordinal, with a sentinel outside the applicable phase. The release exposes no maintenance-event key or aircraft key, so the reported 2,111 source events cannot be independently deduplicated or apportioned to classes. Blank event counts in the CSV and null in JSON mean unavailable. Consecutive flight IDs and matching classes are insufficient evidence of a shared event. [Paper, abstract and §§3.1, 3.5–3.7](https://arxiv.org/html/2210.07317#S3)

The full header contains **36 categories**, with **12,140 before**, **6,504 same** and **10,291 after**. `date_diff` spans −108 to +70 days. All 6,504 same-period flights have a zero offset, as do 1,976 flights labeled before. Use `before_after` to identify the recorded phase. The hierarchy field is populated for 10,581 flights across 4 values (baffle, engine, cylinder and oil) and blank for 18,354. The paper includes a fifth conceptual group, other. [Paper, §§3.6–3.7 and Appendix A](https://arxiv.org/html/2210.07317#A1)

The benchmark header has 19 categories, with 5,602 before (−2 to −1 days) and 5,844 after (+1 to +2 days). Its shared IDs agree with the full header on category, phase, day offset, hierarchy and length. The pre-maintenance ordinal differs for flight 24424 (full 0, benchmark -1). Counts below refer to unique flight IDs. The paper’s Appendix A reports pre-maintenance counts by issue and aggregates the other phases.

**Four direct or mixed categories** mention speed, overspeed, CHT/EGT or oil leak/pressure. Their combined full-header count is 1,024 flights, with 0 represented in the audited partitions. The CHT/EGT and oil leak/pressure categories each have 0 benchmark flights. Other possible signal associations in the table are engineering hypotheses based on label wording. They do not verify causation or show that the three parameters discriminate the classes.

| Category | Hierarchy | Target signal relevance | Full total | Before | Same | After | Benchmark before / after | Scanned |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intake gasket leak/damage | (blank) | indirect hypothesis (RPM; CHT) | 10,140 | 4,244 | 2,274 | 3,622 | 2098 / 2212 | 655 |
| rocker cover leak/loose/damage | (blank) | indirect hypothesis (oil pressure) | 5,219 | 2,157 | 1,167 | 1,895 | 1024 / 1236 | 0 |
| intake tube/bolt/seal/boot loose or damage | (blank) | indirect hypothesis (RPM; CHT) | 1,372 | 556 | 325 | 491 | 269 / 328 | 0 |
| baffle crack/damage/loose/miss | baffle | indirect hypothesis (CHT) | 1,294 | 545 | 262 | 487 | 304 / 296 | 0 |
| baffle plug need repair/replace | baffle | indirect hypothesis (CHT) | 1,142 | 465 | 260 | 417 | 254 / 258 | 0 |
| baffle screw miss/loose | baffle | indirect hypothesis (CHT) | 894 | 348 | 221 | 325 | 211 / 192 | 0 |
| baffle seal loose/damage | baffle | indirect hypothesis (CHT) | 859 | 336 | 216 | 307 | 197 / 186 | 0 |
| engine run rough | engine | indirect hypothesis (RPM) | 670 | 311 | 147 | 212 | 141 / 132 | 0 |
| baffle tie/tie rod loose or damage | baffle | indirect hypothesis (CHT) | 656 | 303 | 138 | 215 | 144 / 131 | 0 |
| engine failure/fire/time out | engine | indirect hypothesis (RPM; CHT; oil pressure) | 643 | 236 | 186 | 221 | 161 / 138 | 0 |
| cylinder compression issue | cylinder | indirect hypothesis (RPM; CHT) | 617 | 302 | 100 | 215 | 143 / 122 | 0 |
| pilot/in-flight noticed issue | (blank) | uncertain | 579 | 317 | 124 | 138 | 75 / 94 | 0 |
| cylinder crack/fail/need part repair | cylinder | indirect hypothesis (RPM; CHT) | 465 | 196 | 106 | 163 | 108 / 95 | 0 |
| engine idle/rpm issue | engine | direct or mixed label (RPM) | 378 | 150 | 101 | 127 | 93 / 69 | 0 |
| engine need repair/reinstall/clean | engine | uncertain | 371 | 148 | 78 | 145 | 80 / 73 | 0 |
| engine/propeller overspeed or damage | engine | direct or mixed label (RPM) | 363 | 137 | 93 | 133 | 94 / 82 | 0 |
| engine seal/tube/bolt loose or damage | engine | indirect hypothesis (oil pressure) | 345 | 144 | 65 | 136 | 76 / 78 | 0 |
| oil cooler need maintenance | oil | indirect hypothesis (oil pressure) | 312 | 123 | 79 | 110 | 75 / 64 | 0 |
| aircraft start/external issue | (blank) | uncertain | 252 | 90 | 74 | 88 | 0 / 0 | 0 |
| cylinder/exhaust push rod/tube damage | cylinder | indirect hypothesis (RPM; CHT) | 251 | 106 | 50 | 95 | 0 / 0 | 0 |
| drain line/tube damage | (blank) | uncertain | 228 | 127 | 36 | 65 | 0 / 0 | 0 |
| baffle rivet loose/miss/damage | baffle | indirect hypothesis (CHT) | 224 | 92 | 47 | 85 | 55 / 58 | 0 |
| cowling miss/loose/damage | (blank) | indirect hypothesis (CHT) | 211 | 89 | 45 | 77 | 0 / 0 | 0 |
| engine crankcase/crankshaft/firewall near repair | engine | indirect hypothesis (oil pressure) | 189 | 99 | 32 | 58 | 0 / 0 | 0 |
| baffle spring damage | baffle | indirect hypothesis (CHT) | 188 | 79 | 35 | 74 | 0 / 0 | 0 |
| cylinder head/exhaust gas temperature issue | cylinder | direct or mixed label (CHT) | 153 | 71 | 32 | 50 | 0 / 0 | 0 |
| magneto failure | (blank) | indirect hypothesis (RPM; CHT) | 141 | 51 | 45 | 45 | 0 / 0 | 0 |
| induction damage/hardware fail | (blank) | indirect hypothesis (RPM; CHT) | 133 | 51 | 32 | 50 | 0 / 0 | 0 |
| oil leak/pressure issue | oil | direct or mixed label (oil pressure) | 130 | 53 | 22 | 55 | 0 / 0 | 0 |
| baffle mount loose/damage | baffle | indirect hypothesis (CHT) | 112 | 42 | 30 | 40 | 0 / 0 | 0 |
| oil return line issue | oil | indirect hypothesis (oil pressure) | 100 | 37 | 23 | 40 | 0 / 0 | 0 |
| cylinder exhaust valve/stuck valve issue | cylinder | indirect hypothesis (RPM; CHT) | 92 | 48 | 14 | 30 | 0 / 0 | 0 |
| baffle bracket loose/damage | baffle | indirect hypothesis (CHT) | 82 | 35 | 17 | 30 | 0 / 0 | 0 |
| oil dipstick/tube need repair | oil | indirect hypothesis (oil pressure) | 51 | 20 | 11 | 20 | 0 / 0 | 0 |
| mixture fail/need adjust | (blank) | indirect hypothesis (RPM; CHT) | 40 | 17 | 8 | 15 | 0 / 0 | 0 |
| spark plug need repair/replace | (blank) | indirect hypothesis (RPM; CHT) | 39 | 15 | 9 | 15 | 0 / 0 | 0 |

Pre-, post- and same-period statuses are directly distinguishable. Relative day offsets are tied to maintenance. Post-maintenance flights are a reference cohort with operational variability and unknown concurrent faults. Pre-maintenance flights carry an associated work-order category, with unknown fault presence or severity at any sample. Same-period flights have ambiguous repair timing. No actual failure timestamp, degradation-onset timestamp, continuous component history or verified run-to-failure trajectory is released. Even the mixed `engine failure/fire/time out` category cannot establish when or whether a particular flight experienced a failure. [Paper, §§3.5–3.7 and 5](https://arxiv.org/html/2210.07317#S5)

## Preliminary feasibility

| Objective | Assessment | Evidence and limitations |
|---|---|---|
| Normal engine behaviour | Supported for a provisional reference | Recorded 1 Hz operating traces and post-maintenance flights support descriptive baselines. Independently healthy labels, complete cylinder coverage and aircraft IDs are unavailable. Three engine measurements leave loading, cooling and operating regime partially observed. |
| Anomaly detection | Exploratory at flight level | Pre/post cohorts and in-flight variation support weakly labeled evaluation. Sample-level anomaly labels, fault timing and calibrated normal limits are unavailable. Maneuvers, environment and data dropout can also alter readings. |
| Fault classification | Limited to maintenance-category proxies | Direct and mixed categories exist, with uneven support. Labels describe associated maintenance, so they cannot establish active fault state or sensor identifiability. Benchmark omits some direct categories. Shared aircraft and events cannot be independently isolated across folds. |
| Degradation monitoring | Snapshot comparisons only | Relative days and pre-maintenance ordinals permit comparisons across cohorts. Anonymized aircraft, event and component IDs preclude reconstructing longitudinal trajectories. There are no onset or severity labels. |
| Remaining Useful Life | Supports a binary maintenance-proximity proxy only | The paper defines a two-day benchmark using pre/post records. There are no verified failure endpoints, component ages, exposure histories or censoring information for failure-time RUL. Maintenance dates represent interventions. |

[Paper, §§3.2, 3.5–3.7, 4.1 and 5](https://arxiv.org/html/2210.07317#S3)

## Unresolved questions

- What units, channels, sensor ranges and recorder conventions apply to CHT and oil pressure in this release?
- Can the publisher provide pseudonymous aircraft, engine and maintenance-event keys for event counts and grouped evaluation?
- Are fault discovery, degradation onset, confirmed failure, repair start/end and component operating exposure available in a separate authorized source?
- What does `cluster` represent, and which aircraft configurations or recorder behaviors explain the cylinder-channel coverage?
- What calendar interval and gaps does the extracted public copy represent? Absolute dates and release archive checksums could not be checked from the extracted files.

## Reproduction

Run `python audit/dataset_audit.py` with the extracted directory layout shown here and the installed versions recorded in JSON. The script scans one Parquet partition at a time, retains a boundary flight if needed, and builds exact numeric histograms. The benchmark sampler inspects one protocol-3 array payload without unpickling or executing constructors. The audit outputs per-flight duration and sequence details in JSON, and category-level counts in CSV.
