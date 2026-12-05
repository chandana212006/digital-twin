# SARF V3 integration

Copy the complete [final package](../models/v3/final/) to the target environment. It includes the fitted
artifact, runtime modules, model metadata, schema and pinned dependencies. Use Python 3.12. Load an
artifact from a trusted source. Its SHA-256 detects accidental mismatch with the accompanying metadata.
The package runs offline without the simulator, training data or training modules.

```python
from sarf_v3.inference import AeroTwin

twin = AeroTwin.load("models/v3/final")  # use "." inside the portable directory
twin.reset()
result = twin.update({
    "rpm": 5000, "map_inhg": 25.0, "cht_c": 110.0, "egt_c": 780.0,
    "oil_press_psi": 58.0, "oil_temp_c": 95.0, "vibration_g": 0.5, "ambient_c": 25.0,
})
```

Input order is determined by keys. RPM is rev/min, MAP is absolute inHg, temperatures are °C,
oil pressure is psi and vibration magnitude is in g. Send samples in time order at one simulated second
per input. Set missing observations to `None` and reset between engine runs. The first 44 samples
warm up state. Missing sensor history can suspend decisions until a full valid context is available.

Outputs include observations, five healthy-reference predictions and residuals, available component
scores, selected class scores, category, alarm, warm-up and data quality. Class IDs 0–3 indicate normal,
thermal, lubrication and vibration. Scores are uncalibrated. An unavailable score or alarm is JSON null.
Specialist fields are null if validation chose an architecture without those components.
Use `result["alarm"]` for the selected decision rather than deriving a new alert from the score.

Run an entire CSV trajectory through `twin.replay_csv(path)`. Use one file per run. Extra columns are
ignored. Batch and streaming are checked against the same held-out trajectory.

```powershell
python -m sarf_v3.demo
python -m sarf_v3.demo --csv trajectory.csv --save replay.jsonl
```
