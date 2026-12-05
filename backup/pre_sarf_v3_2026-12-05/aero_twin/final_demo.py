"""Verify serialized policy and feature equivalence on a complete CAFUC2 flight."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .advanced import F3, extract, on_v1_population, public_probs
from .alarm import decide
from .data import CLASSES, read_flight
from .physics import eligible
from .pipeline import AeroTwin


def replay(model_directory, path, output=None, expected=None):
    twin = AeroTwin.load(model_directory)
    raw = read_flight(path)
    if twin.alarm is None:
        raise ValueError("This replay verifies a V2 artifact")
    matrix, forecasts, _ = extract(raw, twin.coefficients, twin.extended)
    keep = eligible(matrix[:, :F3])
    index = np.flatnonzero(keep)
    batch_prob = (public_probs(twin.classifier, on_v1_population(matrix[keep])[:, :twin.width]).astype(np.float32)
                  if len(index) else np.empty((0, len(CLASSES))))
    segmented = np.r_[True, np.diff(index)!=1]
    batch = decide(batch_prob, segmented, twin.alarm.policy) if len(index) else np.empty(0, dtype=np.uint8)
    if expected is not None:
        np.testing.assert_allclose(batch_prob, expected[0], rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(batch, expected[1])
    start = time.perf_counter()
    results = list(twin.replay_csv(path))
    elapsed = time.perf_counter() - start
    online = [r for r in results if r["class"] is not None]
    np.testing.assert_array_equal([r["class"] is not None for r in results], keep)
    np.testing.assert_array_equal([r["class"] for r in online], batch)
    online_prob = np.array([[r["probabilities"][name] for name in CLASSES] for r in online]).reshape(-1, len(CLASSES))
    np.testing.assert_allclose(online_prob, batch_prob, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(np.array([r["predicted_cht"] for r in results], dtype=float), forecasts[1], equal_nan=True)
    if output:
        with output.open("x", encoding="utf-8") as stream:
            for second, row in enumerate(results):
                stream.write(json.dumps({"second": second, **row}, allow_nan=False)+"\n")
    return {"flight": str(path), "rows": len(raw), "classified_rows": len(online),
            "end_to_end_ms_per_sample": 1000*elapsed/len(raw), "probability_max_absolute_error": (float(np.abs(online_prob-batch_prob).max()) if len(index) else None), "batch_stream_class_match": True}, results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("aero_twin/v2/models/final"))
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    if args.csv is None:
        report = Path("aero_twin/v2/reports/metrics.json")
        args.csv = Path(json.loads(report.read_text(encoding="utf-8"))["replay"]["flight"])
    with threadpool_limits(limits=2):
        print(json.dumps(replay(args.model, args.csv, args.save)[0], indent=2))


if __name__ == "__main__":
    main()



