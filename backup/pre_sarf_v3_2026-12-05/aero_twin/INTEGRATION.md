# AERO-TWIN V2 dashboard and simulator integration

Copy the complete `aero_twin/v2/models/final/` directory to the target machine. It includes the
trained artifact, metadata, Python runtime and exact runtime dependency versions. From that directory,
run `python -m pip install -r requirements.txt` in an isolated environment if those versions are absent.
Use Python 3.12. The checksum in metadata checks artifact integrity. Use joblib only from a trusted origin.

```python
from aero_twin.pipeline import AeroTwin

twin = AeroTwin.load("aero_twin/v2/models/final")  # "." from the portable directory
twin.reset()  # call before a new flight or known cadence break
for rpm, fuel_gph, cylinder_temperatures in telemetry:
    result = twin.update(rpm=rpm, fuel_flow=fuel_gph, cht=cylinder_temperatures)
    if result["anomaly"] is True:
        print(result["class_name"], result["anomaly_score"])
```

Supply one chronologically ordered sample per second per instance. Use **rpm**, **US gal/h**,
and four **°F** readings in CHT1 through CHT4 order. Do not alternate flights on a single instance.
When actual reception skips sample slots, insert missing samples or reset after an irregular timing break.
Simulators can emit the same input triplet. There is no dashboard or API server dependency.

The return dictionary includes observed RPM, fuel and CHT, one-second CHT predictions and residuals,
three uncalibrated class probabilities, their summed anomaly score, the policy-adjusted class,
anomaly flag, warm-up state, and data quality. Classes 0, 1 and 2 mean normal, throttle and thermal.
Anomaly score and policy decision serve different purposes. Use `anomaly` for alert state.
The first 30 samples have no class. Use `None` for missing values. After up to five consecutive
missing samples in a channel, prediction can become unavailable until causal history recovers.
An unscorable row resets the alarm policy and returns null class, probabilities and status.
Use one instance for each concurrent flight.

Offline CSV replay resets state. It expects all six CAFUC2 column headers and ignores extra inputs.

```python
for row in twin.replay_csv("flight.csv"):
    print(row["class_name"], row["data_quality"])
```

From the workspace root, demonstrate the verified CAFUC2 replay and optionally emit JSON Lines.

```powershell
python -m aero_twin.final_demo
python -m aero_twin.final_demo --csv CAFUC2/abnormal_data/engine_power_loss/clean_data_C172R/cleaned_5.csv --save replay.jsonl
```
