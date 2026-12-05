# Sources and methods

## CAFUC2 data

- The four aircraft types, 120 source flights, nominal 1 Hz sample rate, examples of source pairing and archive provenance come from the [Zenodo record](https://zenodo.org/records/19124264) and [Scientific Data descriptor](https://doi.org/10.1038/s41597-026-07733-y).
- The public [throttle injector](https://github.com/lnnnm/CAFUC2_code/blob/main/injection/accelerator_operation.py) writes affected column indices and can perturb CHT, fuel flow and RPM. The [public thermal injector](https://github.com/lnnnm/CAFUC2_code/blob/main/injection/engine_power.py) writes binary labels and adds rising CHT with stochastic noise. The article describes a combustion-loss cooling mechanism. The local release contains two thermal files per source flight with both rising and falling injections. Release records and label columns define this benchmark. The supplementary audit compares metadata, labels, direction and magnitudes.
- CHT is °F, supported by the release's `Target_Rise_F` and [Garmin cockpit reference](https://static.garmin.com/pumac/190-00821-08_0A_Web.pdf#page=21). The same reference identifies fuel flow in US gal/h and engine speed in rpm. Headers lack unit fields. Files have neither timestamps nor independently verifiable gaps, so seconds are inferred from preserved row order and the nominal sampling rate. Upstream release preprocessing may already have filled observations.
- The archive MD5 is `8a1cf50d693f6c0464066687c2eb5798`. The preparation script verifies the sibling ZIP if available and compares SHA-256 of its relevant entries with the corresponding extracted CSVs. The extraction is read-only. No NGAFID data are used.
- A unique whole-file hash of row-aligned latitude, longitude, roll, pitch, heading and track pairs every injected variant to its source. These matching-only columns and all metadata stay outside the model. Four aircraft strata contribute 21/4/5 source flights each to training/validation/test. Out-of-fold residuals use four disjoint source-flight folds inside training. Validation and testing use the thermal model fitted on all normal training baselines.
- Six input channels share the same precision across variants (1 rpm, 0.01 US gal/h, 0.1 °F). This limits fine-grained formatting leakage. Raw data and sampled extremes are preserved. Gaps use only up to five prior rows and reset across flights. Every feature set uses the same rows with a finite F3 vector and 30 rows of history. Training retains eligible labelled anomalies and samples normal rows proportionally within each variant using a fixed seed. Full eligible validation and test prevalence is preserved, including repeated clean sections of paired variants.

## Thermal predictions

The lumped capacity equation `C dT/dt = Q_in − hA(T − T_ambient)` motivates
`dT/dt ≈ a F + b N − c T + d`. The model fits four constrained least-squares regressions on
normal training flights using a 1-second Euler step with `0.00001 ≤ c ≤ 0.99` per second.
The discrete pole `1 − c` is positive and strictly below 1. An h-step forecast starts at the
observation h rows earlier and rolls forward over the RPM and fuel flow known through the previous row.
Current CHT is used to form the residual after the forecast. This is a rolling conditional hindcast at
horizons 1, 5 and 30, with past observed controls. The forecast evaluation compares persistence on the
same valid targets. Design condition numbers and fuel–RPM correlation quantify identifiability limits.
Unmeasured ambient temperature, mixture, load and airflow make the coefficients effective parameters.
Prior work combines residuals and data-driven engine classification on an engine test bed. [Engine Fault Diagnosis Combining Model-based Residuals and Data-Driven Classifiers](https://doi.org/10.1016/j.ifacol.2019.09.046).

## Models and evaluation

- Logistic regression uses standardized inputs and balanced class weights. Random forest uses 64 trees,
  depth 14, a 70% per-tree sample and balanced class weights. Histogram gradient boosting uses
  100 iterations, 23 maximum leaves, balanced weights, L2 regularization and disabled internal early stopping.
  Two worker/BLAS threads cap fitting and batch inference. See the
  [logistic regression API](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
  and [ensemble guide](https://scikit-learn.org/stable/modules/ensemble.html).
- F1 uses six channels. F2 adds one-step differences, 5/30-s means, population standard deviations and
  changes plus CHT spread. F3 adds signed and absolute 1-, 5- and 30-s residuals and 5-s rolling metrics
  and changes of the 1-s residual. All rolling statistics stop at flight boundaries.
- Classifier and feature selection use validation macro F1. Ties use the smaller anomaly-class F1,
  then fitting time. All nine test results are shown. Flight bootstrap resamples whole source groups with
  paired variants fixed together. F3−F2 effects reuse the same 1,000 group resamples and all test predictions.
  See [grouped evaluation](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data).
- CUSUM and the threshold detector use 1-s RPM/fuel changes and four 1-s thermal residuals,
  standardized with normal out-of-fold training reference means and SDs (minimum SD 0.01).
  CUSUM clips inputs to ±8 to limit the leverage of extreme injector jumps. Positive and negative paths
  use `max(0, S ± z − k)`, and the maximum over paths alarms above H. Accumulation resets at flight/gap
  boundaries. During uninterrupted telemetry a path can recover below H as opposite or quiet evidence
  accumulates. The threshold baseline alarms on the maximum absolute standardized deviation.
  Binary F1 on validation chooses k/H and the threshold. [NIST CUSUM handbook](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc323.htm).
- Binary comparisons collapse any predicted anomaly class. Pointwise scores use shared eligible rows.
  An event is a contiguous interval. Detection requires any alarm inside a labelled interval, and delay is
  the first overlap minus event onset, including zero for an alarm already active at onset. An alarm
  beginning in a normal interval counts once as a false start. Unscored rows generate no alarms and
  eligible normal seconds define the exposure denominator. Event metrics retain unscored portions of
  labelled events. F1 scores never modify predictions using label intervals.
  [Kim et al. on point adjustment](https://arxiv.org/abs/2109.05257).
- Training timings include scaling and fitting where relevant. Batch latency measures test-set
  predict_proba on cached features, excluding feature extraction. Streaming replay also measures
  full CSV parsing, causal features, thermal model and prediction. These are local host timings.
- The experiment measures detection of synthetic faults in general aviation. It cannot establish
  fault diagnosis on real engines, MALE UAV readiness, physical identifiability, or transfer to a new aircraft type.


## V2 development

- The original benchmark and split stay fixed. Decision thresholds use full validation flights.
  Causal class-specific activation and finite hysteresis are separate from the uncalibrated model probabilities.
  Threshold selection follows validation-only evaluation principles described in the
  [scikit-learn threshold documentation](https://scikit-learn.org/stable/modules/classification_threshold.html).
- Extra Trees uses randomized tree partitioning with controlled depth. See the
  [Extra Trees API](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesClassifier.html).
  The hierarchical candidate multiplies gate and conditional type probabilities. Thermal rise and drop
  scores are combined at the public output. XGBoost was unavailable to the active environment. Its histogram
  training option is described in the [XGBoost parameter reference](https://xgboost.readthedocs.io/en/stable/parameter.html).
- F4 preserves F3 and appends trailing signed accumulation, trailing median residual, cross-cylinder
  contrasts, signed extrema and normalized RPM–fuel rate mismatches. RPM and fuel scale factors
  (3,000 rpm and 20 US gal/h) are engineering normalizers, with no fitted or calibrated mixture interpretation.
  V2 recreates the V1 train-only thermal folds for appended features and verifies the F3 prefix against V1 caches.
- Blocks for permutation preserve short temporal structure and operating strata while retaining all four CHT
  channels together. The perturbations can break dependencies between sensors and cannot identify causal effects.
  The noise SD values are scenario magnitudes. They are compared with native CAFUC2 changes; they are not claimed
  as measured avionics noise. The CAFUC2 metadata supports °F. RPM and US gal/h follow the
  [Garmin Cessna Nav III maintenance reference](https://static.garmin.com/pumac/G1000%3ACessnaNavIII_LineMaintenanceManual.pdf#page=108).


The two robustness-oriented candidates reuse training flights only. The noise-augmented variant adds
perturbed copies of about half the cached training rows, with each whole flight receiving the lower
scenario or 45% of the severe scenario before features are computed. The fall specialist fits a
binary fall detector and uses the cube of its score as a bounded weight on the thermal output of
the original F3 histogram booster. Neither construction changes the official validation/test samples.
