"""Replay a held-out flight and verify streaming predictions against batch."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .data import CLASSES, read_flight
from .physics import features, eligible
from .pipeline import AeroTwin


def replay(output, dataset, csv=None, save=None):
    reports = output / "reports"
    selection = json.loads((reports / "representative_flight.json").read_text(encoding="utf-8"))
    path = csv if csv else dataset / selection["path"]
    twin = AeroTwin.load(output / "models")
    raw = read_flight(path)
    x, thermal, _ = features(raw, twin.coefficients)
    mask = eligible(x)
    expected_probs = (twin.classifier.predict_proba(x[mask, :twin.width])
                      if mask.any() else np.empty((0, len(CLASSES))))
    start = time.perf_counter()
    records = list(twin.replay_csv(path))
    elapsed = time.perf_counter() - start
    stream_mask = np.array([r["class"] is not None for r in records])
    np.testing.assert_array_equal(stream_mask, mask)
    stream_probs = np.array([[r["probabilities"][name] for name in CLASSES] for r in records if r["class"] is not None]).reshape(-1, len(CLASSES))
    np.testing.assert_allclose(stream_probs, expected_probs, rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal([r["class"] for r in records if r["class"] is not None], expected_probs.argmax(axis=1))
    np.testing.assert_allclose(np.asarray([r["predicted_cht"] for r in records], dtype=float), thermal[1], equal_nan=True)
    if save:
        with save.open("x", encoding="utf-8") as stream:
            for row, row_result in enumerate(records):
                stream.write(json.dumps({"second": row, **row_result}, allow_nan=False) + "\n")
    summary = {"flight": selection["path"] if csv is None else str(path), "rows": len(records),
               "classified_rows": int(mask.sum()), "stream_batch_agree": True,
               "probability_max_absolute_error": float(np.abs(stream_probs - expected_probs).max()) if mask.any() else None,
               "end_to_end_us_per_input_row": elapsed * 1e6 / len(records),
               "latency_includes_csv_parsing": True}
    if csv is None:
        (reports / "streaming_replay.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("aero_twin/run"))
    parser.add_argument("--data", type=Path, default=Path("CAFUC2"))
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--save", type=Path, help="Optional JSON Lines output")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        print(json.dumps(replay(args.output, args.data, args.csv, args.save), indent=2))


if __name__ == "__main__":
    main()


