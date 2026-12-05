# AERO-TWIN V2 model card

**Model** · Histogram Gradient Boosting with F3 and a validation-selected alarm policy.
**Artifact** · [Final package](v2/models/final), 0.44 MB model, Python 3.12.

## Intended use

Research and demonstration with CAFUC2-like telemetry at 1 Hz. Outputs normal, throttle anomaly or thermal anomaly. Use one stateful instance per flight. The package runs offline without training telemetry. Field operation, safety-critical decisions and aircraft deployment have no validation in this study.

## Inputs and outputs

RPM in rpm, fuel flow in US gal/h and four CHT channels in °F. The grey-box model uses earlier RPM, fuel flow and CHT to predict cylinder temperature. Classifiers operate on the ordered features in [model metadata](v2/models/final/metadata.json). Thresholds and alarm settings are versioned with the model. Returned probabilities are uncalibrated. Use the policy-adjusted anomaly flag for the alert state.

## Evaluation and known failure modes

- Validation macro F1 0.6263 on 16 source-flight groups. Exploratory macro F1 0.6140 on 20 previously viewed test groups (627,540 shared eligible rows).
- Binary F1 0.3753, 24.40 false starts per normal hour, 44.8% event recall and 1.23% of normal time under alarm.
- Recall by anomaly family was 29.4% throttle, 92.1% CHT rise and 0.0% CHT drop. High false alarms, missed events and injection-family differences limit applicability.
- In matched validation stress checks, macro F1 moved from 0.6157 clean to 0.4525 with lower noise and 0.2826 with V1 noise. The noise levels are synthetic scenarios and sensor hardware accuracy is unverified.
- Replay latency was 5.57 ms/sample on this host, including feature extraction.
- CAFUC2 labels represent synthetic injected anomalies over real baseline telemetry. No real-engine fault evidence, probability calibration, or separate confirmation set was available.

[Integration guide](INTEGRATION.md) · [Results](v2/reports/results.md) · [Sources](SOURCES.md)
