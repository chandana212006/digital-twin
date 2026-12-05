"""Run with python audit/dataset_audit.py from any directory."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import pickletools
import sys

import numpy as np
import pandas as pd
import pyarrow
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "audit"
FULL = ROOT / "all_flights/all_flights"
SUB = ROOT / "2days/2days"
ID, STEP = "Master Index", "timestep"
TARGETS = ["E1 RPM", *[f"E1 CHT{i}" for i in range(1, 5)], "E1 OilP"]
DIRECT = {
    "engine idle/rpm issue", "engine/propeller overspeed or damage",
    "cylinder head/exhaust gas temperature issue", "oil leak/pressure issue",
}
INDIRECT = {
    "RPM": ("engine run rough", "intake", "induction", "magneto", "mixture",
            "spark plug", "cylinder", "engine failure"),
    "CHT": ("baffle", "cowling", "cylinder", "intake", "induction", "mixture",
            "spark plug", "magneto", "engine failure"),
    "oil pressure": ("oil ", "rocker cover", "engine seal", "engine crankcase", "engine failure"),
}
PCTS = np.array([1, 5, 25, 50, 75, 95, 99])


class Distribution:
    """Exact order statistics from observed value frequencies."""
    def __init__(self):
        self.counts = Counter()
        self.quality = Counter(dict(null=0, nan=0, positive_inf=0, negative_inf=0))

    def add(self, values, null=0):
        self.quality.update({
            "null": null, "nan": int(np.isnan(values).sum()) - null,
            "positive_inf": int(np.isposinf(values).sum()),
            "negative_inf": int(np.isneginf(values).sum()),
        })
        values, counts = np.unique(values[np.isfinite(values)], return_counts=True)
        self.counts.update(dict(zip(values.tolist(), counts.tolist())))

    def summary(self):
        values = np.array(sorted(self.counts), dtype=float)
        weights = np.array([self.counts[v] for v in values], dtype=np.int64)
        ends = weights.cumsum()
        n = int(ends[-1])
        mean = float(np.average(values, weights=weights))
        rank = (n - 1) * (PCTS / 100)
        lo = values[np.searchsorted(ends, np.floor(rank), side="right")]
        hi = values[np.searchsorted(ends, np.ceil(rank), side="right")]
        pct = lo + (hi - lo) * (rank % 1)
        return dict(self.quality, finite=n, distinct_finite=len(values),
                    negative=int(weights[values < 0].sum()), zero=self.counts[0],
                    min=float(values[0]), max=float(values[-1]), mean=mean,
                    median=float(pct[3]), std_population=float(np.sqrt(
                        np.average((values - mean) ** 2, weights=weights))),
                    percentiles=dict(zip(map(str, PCTS), pct.tolist())))


def distribution(values):
    acc = Distribution()
    acc.add(np.asarray(values, dtype=float))
    return acc.summary()


def inventory():
    result = defaultdict(lambda: dict(files=0, bytes=0))
    for base in (FULL, SUB):
        for path in sorted(base.rglob("*")):
            if path.is_file():
                folder = path.parent.relative_to(ROOT).as_posix()
                kind = path.suffix or "(extensionless)"
                group = result[f"{folder}/{kind}"]
                group["files"] += 1
                group["bytes"] += path.stat().st_size
                if kind != ".parquet":
                    group.setdefault("names", []).append(path.name)
    return dict(result)


def scan_partitions(header):
    files = sorted((FULL / "one_parq").glob("part.*.parquet"),
                   key=lambda p: int(p.name.split(".")[1]))
    partitions_available = len(files)
    files = files[:10]
    if len(files) != 10:
        raise ValueError("Expected at least 10 telemetry partitions")
    schema = pq.ParquetFile(files[0]).schema_arrow
    sensors = {c: Distribution() for c in TARGETS}
    flights, counts, samples = {}, Counter(), []
    coverage = Counter()
    subset_sensors = {c: Distribution() for c in TARGETS}
    subset_ids = set(pd.read_csv(SUB / "flight_header.csv")[ID])
    carry = None
    for number, path in enumerate(files, 1):
        parquet = pq.ParquetFile(path)
        if not parquet.schema_arrow.equals(schema):
            raise ValueError(f"Schema mismatch in {path}")
        table = parquet.read(columns=[ID, STEP, "cluster", *TARGETS])
        data = table.to_pandas(ignore_metadata=True)
        if data[[ID, STEP]].isna().any().any():
            raise ValueError(f"Null sequence key in {path}")
        counts["observations"] += len(data)
        finite = np.isfinite(data[TARGETS].to_numpy())
        counts["all_six_finite_rows"] += int(finite.all(axis=1).sum())
        counts["any_cht_finite_rows"] += int(finite[:, 1:5].any(axis=1).sum())
        for col, acc in sensors.items():
            acc.add(data[col].to_numpy(), table[col].null_count)
        mask = data[ID].isin(subset_ids).to_numpy()
        counts["benchmark_linked_raw_rows"] += int(mask.sum())
        for col, acc in subset_sensors.items():
            nulls = table[col].is_null().to_numpy(zero_copy_only=False)
            acc.add(data[col].to_numpy()[mask], int(nulls[mask].sum()))
        if number == 1:
            sample = data.iloc[:3].copy()
            sample.insert(0, "file", path.name)
            samples = json.loads(sample.to_json(orient="records", double_precision=12))

        # Dask guarantees partition order by flight ID. Carry boundary flights.
        if carry is not None:
            if carry[ID].iloc[0] > data[ID].min():
                raise ValueError(f"Partition key order violated in {path}")
            data = pd.concat([carry, data], ignore_index=True)
        last = data[ID].max()
        carry = data.loc[data[ID].eq(last)]
        groups = data if number == len(files) else data.loc[data[ID].ne(last)]
        for flight_id, group in groups.groupby(ID, sort=False):
            if int(flight_id) in flights:
                raise ValueError(f"Flight {flight_id} returned after its partition boundary")
            steps = group[STEP].to_numpy()
            ordered = np.unique(steps)
            repeats = len(steps) - len(ordered)
            span = int(ordered[-1] - ordered[0])
            gaps = span + 1 - len(ordered)
            counts["repeated_key_rows"] += repeats
            counts["flights_with_repeated_keys"] += bool(repeats)
            counts["missing_steps_inside_span"] += gaps
            counts["flights_with_gaps_inside_span"] += bool(gaps)
            counts["nonzero_start_flights"] += int(ordered[0] != 0)
            counts["negative_timestep_rows"] += int((steps < 0).sum())
            backwards = int((np.diff(steps) < 0).sum())
            counts["stored_backward_transitions"] += backwards
            counts["flights_with_stored_backward_transitions"] += bool(backwards)
            counts["distinct_cluster_values_sum_per_flight"] += group.cluster.nunique()
            channels = np.isfinite(group[TARGETS].to_numpy()).any(axis=0)
            coverage[int(channels[1:5].sum())] += 1
            for col, available in zip(TARGETS, channels):
                counts[f"flights_with_finite_{col}"] += bool(available)
            flights[int(flight_id)] = dict(rows=len(steps), min_step=int(ordered[0]),
                                         max_step=int(ordered[-1]), span_seconds=span,
                                         repeated_keys=repeats, missing_steps=gaps)
        if number % 50 == 0 or number == len(files):
            print(f"Parquet {number}/{len(files)}", flush=True)

    repeated_ids = {fid for fid, record in flights.items() if record["repeated_keys"]}
    counts["exact_full_duplicate_rows"] = 0
    if repeated_ids:
        # Equal full rows necessarily share the flight ID and timestep.
        candidates = defaultdict(list)
        for path in files:
            parquet = pq.ParquetFile(path)
            ids = parquet.read(columns=[ID])[ID].to_numpy()
            selected = np.isin(ids, list(repeated_ids))
            if selected.any():
                records = parquet.read().to_pandas(ignore_metadata=True).loc[selected]
                for fid, group in records.groupby(ID):
                    candidates[int(fid)].append(group)
        counts["exact_full_duplicate_rows"] = sum(
            int(pd.concat(groups, ignore_index=True).duplicated().sum())
            for groups in candidates.values()
        )
    counts["unique_flights"] = len(flights)
    counts["header_ids_outside_scan"] = len(set(header.index) - flights.keys())
    counts["telemetry_only_ids"] = sorted(flights.keys() - set(header.index))
    counts["rows_disagree_with_header_length"] = sum(
        bool(record["rows"] != header.at[fid, "flight_length"])
        for fid, record in flights.items() if fid in header.index
    )
    return dict(schema={f.name: str(f.type) for f in schema}, counts=dict(counts),
                partition_count=len(files), partitions_available=partitions_available,
                files_scanned=[path.name for path in files], cht_channel_count_by_flight=dict(coverage),
                samples=samples, sensors={c: a.summary() for c, a in sensors.items()},
                benchmark_linked_raw_sensors={c: a.summary() for c, a in subset_sensors.items()},
                duration_span_seconds=distribution([r["span_seconds"] for r in flights.values()]),
                complete_flight_span_seconds=distribution([r["span_seconds"] for fid, r in flights.items()
                    if fid in header.index and r["rows"] == header.at[fid, "flight_length"]]),
                header_flight_length=distribution(header.flight_length), flights=flights)


def benchmark_sample(header, source_columns):
    """Inspect the first array without executing pickle opcodes."""
    with (SUB / "flight_data.pkl").open("rb") as stream:
        opcodes = pickletools.genops(stream)
        protocol, version, _ = next(opcodes)
        if protocol.name != "PROTO" or version != 3:
            raise ValueError("Unexpected benchmark pickle protocol")
        integers, strings = [], set()
        shape = None
        previous = None
        for op, arg, _ in opcodes:
            if op.name in {"BININT", "BININT1", "BININT2"}:
                integers.append(arg)
            elif op.name == "TUPLE2":
                shape = tuple(integers[-2:])
            elif op.name == "BINUNICODE":
                strings.add(arg)
            elif op.name == "BINBYTES":
                fid = integers[0]
                if (strings != {"f2", "<"} or previous != "NEWTRUE" or
                        shape != (int(header.at[fid, "flight_length"]), len(source_columns))
                        or len(arg) != 2 * shape[0] * shape[1]):
                    raise ValueError("Unexpected benchmark sample encoding")
                values = np.frombuffer(arg, dtype="<f2").reshape(shape, order="F")
                sample = pd.Series(values[0], index=source_columns).loc[TARGETS]
                return dict(flight_id=fid, shape=shape, dtype="little-endian float16",
                            first_row=json.loads(sample.to_json()), payloads_scanned=1)
            previous = op.name
    raise ValueError("Missing benchmark sample array")


def maintenance(header, benchmark, flights):
    output = []
    for label, frame in header.groupby("label"):
        sub = benchmark.loc[benchmark.label.eq(label)]
        counts = frame.before_after.value_counts()
        sub_counts = sub.before_after.value_counts()
        direct = label in DIRECT
        if direct:
            signals = (["CHT"] if label.startswith("cylinder") else
                       ["oil pressure"] if label.startswith("oil") else ["RPM"])
        else:
            signals = [signal for signal, prefixes in INDIRECT.items()
                       if label.startswith(prefixes)]
            if label.startswith("rocker cover"):
                signals = ["oil pressure"]
        output.append(dict(label=label,
                           hierarchy="; ".join(sorted(frame.hierarchy.fillna("(blank)").unique())),
                           relevance="direct or mixed label" if direct else
                           "indirect hypothesis" if signals else "uncertain",
                           signals="; ".join(signals), full_flights=len(frame),
                           flights_in_10_partitions=sum(fid in flights for fid in frame.index),
                           full_before=int(counts.get("before", 0)),
                           full_same=int(counts.get("same", 0)), full_after=int(counts.get("after", 0)),
                           benchmark_flights=len(sub), benchmark_before=int(sub_counts.get(1, 0)),
                           benchmark_after=int(sub_counts.get(0, 0)), event_count=None))
    return pd.DataFrame(output).sort_values(["full_flights", "label"], ascending=[False, True])


def serialize_numpy(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported JSON value {type(value)}")


def main():
    header = pd.read_csv(FULL / "flight_header.csv").set_index(ID, verify_integrity=True)
    bench = pd.read_csv(SUB / "flight_header.csv").set_index(ID, verify_integrity=True)
    raw = scan_partitions(header)
    source = pd.read_csv(SUB / "stats.csv", nrows=0).columns[1:24].tolist()
    if source != list(raw["schema"])[:23]:
        raise ValueError("Benchmark channel order differs from raw schema")
    benchmark = dict(header_flights=len(bench), header_recorded_samples=int(bench.flight_length.sum()),
                     sample=benchmark_sample(bench, source))
    common = header.index.intersection(bench.index)
    label_summary = dict(
        published_event_count=2111, local_event_count=None, aircraft_count=None,
        header_recorded_samples=int(header.flight_length.sum()),
        header_flights=len(header), categories=header.label.nunique(),
        phase_counts=header.before_after.value_counts().to_dict(),
        hierarchy_counts=header.hierarchy.fillna("(blank)").value_counts().to_dict(),
        relative_day_min=int(header.date_diff.min()), relative_day_max=int(header.date_diff.max()),
        phase_zero_day_counts=header.loc[header.date_diff.eq(0), "before_after"].value_counts().to_dict(),
        phase_relative_day_disagreements=int((header.before_after.map(
            {"before": -1, "same": 0, "after": 1}) != np.sign(header.date_diff)).sum()),
        number_flights_before_counts=header.number_flights_before.value_counts().sort_index().to_dict(),
        full_header_columns=header.reset_index().columns.tolist(),
        benchmark_header_columns=bench.reset_index().columns.tolist(),
        full_header_missing=header.isna().sum().to_dict(),
        benchmark_header_missing=bench.isna().sum().to_dict(),
        benchmark_header_overlap=len(common), benchmark_categories=bench.label.nunique(),
        benchmark_header_disagreements={
            col: int((header.loc[common, col].fillna("") != bench.loc[common, col].fillna("")).sum())
            for col in ["label", "date_diff", "flight_length", "number_flights_before", "hierarchy"]
        },
        benchmark_phase_disagreements=int((header.loc[common, "before_after"] !=
                                           bench.loc[common, "before_after"].map({0: "after", 1: "before"})).sum()),
        sample=json.loads(header.reset_index().head(3).to_json(orient="records")))
    ordinal = "number_flights_before"
    ordinal_mismatch = common[header.loc[common, ordinal].ne(bench.loc[common, ordinal])]
    label_summary["benchmark_ordinal_mismatches"] = [
        dict(flight_id=int(fid), full=int(header.at[fid, ordinal]), benchmark=int(bench.at[fid, ordinal]))
        for fid in ordinal_mismatch
    ]
    label_summary["benchmark_relative_day_counts_by_phase"] = {
        str(phase): group.date_diff.value_counts().sort_index().to_dict()
        for phase, group in bench.groupby("before_after")
    }
    result = dict(runtime=dict(python=sys.version.split()[0], numpy=np.__version__,
                               pandas=pd.__version__, pyarrow=pyarrow.__version__),
                  inventory=inventory(), nominal_hz=1,
                  units={"E1 RPM": "rev/min", "E1 OilP": None, **{c: None for c in TARGETS[1:5]}},
                  raw=raw, benchmark=benchmark, maintenance=label_summary)
    table = maintenance(header, bench, raw["flights"])
    table.to_csv(OUT / "maintenance_distribution.csv", index=False)
    (OUT / "dataset_statistics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False, default=serialize_numpy) + "\n", encoding="utf-8")
    print(f"Audited {raw['counts']['observations']:,} rows in {raw['partition_count']} partitions.")


if __name__ == "__main__":
    main()

