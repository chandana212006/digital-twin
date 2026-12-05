# AERO-TWIN

A CPU-only CAFUC2 benchmark and streaming Python API for three classes using six channels.
The code uses rpm, US gal/h and °F at one sample per second.

## Reproduce

Run from the directory containing the local `CAFUC2/normal_data` and `CAFUC2/abnormal_data`
folders. The benchmark used Python 3.12 and the already installed versions in
[requirements.txt](requirements.txt). Exact versions and seed 42 are in
[metrics.json](run/reports/metrics.json). The local archive and extracted benchmark files were checked
against Zenodo. The dataset reference and archive hash are in [SOURCES.md](SOURCES.md).

```powershell
$env:LOKY_MAX_CPU_COUNT = '2'
$env:OPENBLAS_NUM_THREADS = '2'
python -m unittest aero_twin.test_twin -v
python -m aero_twin.train --smoke --output aero_twin/smoke
python -m aero_twin.train --data CAFUC2 --output aero_twin/run
python -m aero_twin.report_cli --output aero_twin/run
python -m aero_twin.demo --output aero_twin/run --data CAFUC2
python -m aero_twin.audit --output aero_twin/run --data CAFUC2
python -m aero_twin.robustness --output aero_twin/run
python -m aero_twin.transfer --output aero_twin/run
python -m aero_twin.report_cli --output aero_twin/run
```

Training includes evaluation and report generation. Repeating it with the same inputs and output
directory reuses prepared telemetry, split feature matrices, fitted models and predictions.
Use a new output directory for a clean run after changing any inputs, features, algorithms, or run mode.
Smoke outputs use 20 source flights and reduced model budgets. The main run uses 120 source flights.
Pass `--csv PATH --save OUTPUT.jsonl` to the demo for an alternate flight and per-row output.

## Dashboard API

```python
from aero_twin.pipeline import AeroTwin

twin = AeroTwin.load("aero_twin/run/models")
result = twin.update(rpm=2360, fuel_flow=9.8, cht=[305.1, 312.0, 319.7, 308.4])

# The replay iterator resets state. For a live flight, issue twin.reset() at each flight boundary.
for result in twin.replay_csv("flight.csv"):
    print(result["class"], result["data_quality"])
```

The API returns four observed CHTs, predicted CHTs and residuals, class ID/name, anomaly flag,
class probabilities, warm-up and data-quality status. Probabilities are uncalibrated.
The first 30 input rows are warm-up. Use `None` or NaN for a missing reading. The pipeline
carries valid data forward for up to five samples per channel. Long or initial gaps can yield
`unavailable` with a null class and probabilities. Quality `filled_history` signals recent fills.
The CSV header uses the six CAFUC2 sensor names and rows in chronological order.
Load only joblib files you generated or trust. Loading a serialized estimator executes
Python deserialization.

## Deliverables

- [Presentation brief](run/reports/presentation_summary.md) and [full findings](run/reports/results.md)
- [Metrics](run/reports/metrics.json), [comparison CSV](run/reports/model_comparison.csv), and [split manifest](run/reports/split_manifest.csv)
- [Figures](run/reports/figures), [streaming replay](run/reports/streaming_replay.json), and [selected artifact](run/models/aero_twin.joblib)
- [Release audit](run/reports/release_audit.md) and [robustness](run/reports/robustness.md) and [aircraft transfer](run/reports/aircraft_transfer.md)


## V2 final delivery

The V1 benchmark, trained models, cached features and plots remain under `aero_twin/run/`.
V2 uses the same source-flight partitions and model foundation. See the
[V2 results](v2/reports/results.md), [presentation brief](v2/reports/presentation_summary.md),
[model card](MODEL_CARD.md), [integration guide](INTEGRATION.md), and [portable final package](v2/models/final).

Run from the workspace root.

```powershell
$env:LOKY_MAX_CPU_COUNT = '2'
$env:OPENBLAS_NUM_THREADS = '2'
python -m aero_twin.optimize --stage a
python -m aero_twin.optimize
python -m unittest aero_twin.test_twin aero_twin.test_final -v
python -m aero_twin.final_demo
```

The optimizer reads V1, separately checkpoints V2, and freezes model and alarm settings on validation
before generating exploratory metrics on the previously viewed V1 test flights. Use a new V2 output
directory for a changed experiment to avoid stale cached results. No additional dataset is required.
