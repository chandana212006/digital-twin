# AERO-TWIN presentation brief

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

- Random Forest / F3 won validation at **0.4857** macro F1 and scored **0.4861** on test.
- For the selected algorithm, F3 − F2 was **+0.0305** test macro F1 (paired 95% CI +0.0142 to +0.0480).
- Binary F1 was **0.1780** for selected ML, **0.0771** for CUSUM and **0.1769** for the direct threshold. ML detected **50.7%** of events with **81.4** false alarm starts per normal hour. The direct threshold detected **15.7%** with **22.1** false starts per normal hour.
- Selected per-class F1 was **0.951** normal, **0.111** throttle, and **0.396** thermal. Thermal recall differed sharply by injection family, at **97.3%** for rises and **9.2%** for drops.
- Selected fit took **45.26 s**. Cached-feature batch inference took **2.81 µs/sample** on this CPU.
- See [the full comparison and thermal forecasts](results.md), [all metrics](metrics.json) and [the nine figures](figures/).

## Limitations and future work

The held-out flights share aircraft types and synthetic injectors with training. Paired variants reuse normal
segments, so confidence intervals resample original flights. Labels describe injected intervals. Abrupt transitions,
rounding and injector noise can differ from real engine faults. The energy-balance coefficients absorb missing
load, ambient temperature and airflow and cannot identify physical constants independently. Probabilities are
uncalibrated. Real-fault telemetry, aircraft-held-out validation, timing metadata and probability calibration
would help assess transfer and deployment suitability.

The held-out replay scored 6,973 of 7,003 rows. Streaming and batch probabilities agreed to a maximum absolute difference of 0. Streaming averaged 4.29 ms per input row, including CSV parsing.

In the four-flight stress test, independent sensor noise reduced macro F1 from **0.4710** to **0.0138** on matched rows. The benchmark gains depend on the telemetry and injection characteristics.

[Verified streaming replay](streaming_replay.json) · [Robustness checks](robustness.md) · [Exploratory aircraft-held-out transfer](aircraft_transfer.md) · [Release audit](release_audit.md)
