# SARF V3 model card

## Intended use

Offline synthetic-telemetry research and demonstrator integration. Input is one-hertz telemetry from
eight channels. The output is one of four mutually exclusive conditions. This release uses a
validation-selected architecture, with the exact variant and operating policy in
[package metadata](../models/v3/final/metadata.json).

## Data and evaluation

RavenClaw-derived synthetic runs use simulated RPM, manifold absolute pressure, CHT, EGT, oil
pressure, oil temperature, vibration magnitude and ambient temperature. Train, validation, test and
robustness are disjoint by simulated engine identity. All tested comparisons share evaluation
eligibility. Labels begin at simulated activation and can precede a measurable effect.
[Metrics](../reports/v3/metrics.json) include class and severity breakdowns, group-bootstrap
intervals, false starts, time under alarm, detection delay and missing event counts.

## Constraints

The outputs are uncalibrated scores. The first 44 samples are a warm-up. Insufficient valid
telemetry suspends classification. Effects in real engines, real misfire diagnosis and deployment
readiness have not been established. The simulation omits simultaneous faults and sensor drift.
The independent robustness cohorts remain synthetic and use the same physical equation family.
Preserve the original sensor units and cadence when replaying data. Load artifacts from trusted
sources. [Integration](INTEGRATION.md) · [Results and unmet targets](../reports/v3/results.md).
