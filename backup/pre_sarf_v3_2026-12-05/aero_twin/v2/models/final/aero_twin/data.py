"""CAFUC2 provenance, label verification, and grouped splits."""

import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

SENSORS = ["E1 RPM", "E1 FFlow", *[f"E1 CHT{i}" for i in range(1, 5)]]
TRACE = ["Latitude", "Longitude", "Roll", "Pitch", "HDG", "TRK"]
SCALE = np.array([1, 100, 10, 10, 10, 10])
CLASSES = ["Normal", "Throttle anomaly", "Thermal anomaly"]
SEED = 42
ARCHIVE_MD5 = "8a1cf50d693f6c0464066687c2eb5798"
KINDS = {"accelerrator_operation": 1, "engine_power_loss": 2}


def quantize(x):
    x = np.array(x, dtype=float, copy=True)
    x[~np.isfinite(x)] = np.nan
    return np.round(x * SCALE) / SCALE


def intervals(active):
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    return edges.reshape(-1, 2)


def read_flight(path, kind=None):
    frame = pd.read_csv(path, usecols=lambda c: c in SENSORS + TRACE + ["label"],
                        dtype={"label": str})
    required = set(SENSORS + (TRACE if kind is not None else []))
    if not required <= set(frame) or not len(frame):
        raise ValueError(f"Missing telemetry in {path}: {required - set(frame)}")
    x = frame[SENSORS].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if kind is None:
        return x
    y = np.zeros(len(x), dtype=np.uint8)
    if kind:
        if "label" not in frame:
            raise ValueError(f"Missing label column in {path}")
        pattern = r"(?:0|(?:[1-9]\d*)(?:,[1-9]\d*)*)" if kind == 1 else r"[01]"
        labels = frame["label"]
        if not labels.str.fullmatch(pattern, na=False).all():
            raise ValueError(f"Unexpected labels in {path}")
        if kind == 1:
            header = pd.read_csv(path, nrows=0).columns.tolist()
            for label in set(labels) - {"0"}:
                if any(int(i) >= header.index("label") for i in label.split(",")):
                    raise ValueError(f"Invalid column index in {path}")
        y[labels != "0"] = kind
    trace = np.ascontiguousarray(frame[TRACE].to_numpy(dtype="<f8"))
    return x, y, hashlib.sha256(trace).hexdigest()


def split_groups(groups, smoke=False):
    rng = np.random.default_rng(SEED)
    result = {}
    groups = sorted(set(groups))
    for aircraft in sorted({g.split("/")[0] for g in groups}):
        items = rng.permutation([g for g in groups if g.startswith(aircraft + "/")])
        n = len(items)
        n_test = int(np.floor(n * .15 + .5))
        n_valid = int(np.ceil(n * .15) if n % 20 != 10 else np.floor(n * .15))
        if min(n_test, n_valid, n - n_test - n_valid) < 1:
            raise ValueError("Need more source flights per aircraft")
        partitions = (items[n_test + n_valid:], items[n_test:n_test + n_valid], items[:n_test])
        for name, members, limit in zip(("train", "validation", "test"), partitions, (3, 1, 1)):
            for group in members[:limit] if smoke else members:
                result[str(group)] = name
    return result


def verify_archive(root, files):
    archive = root.parent / "CAFUC2.zip"
    if not archive.is_file():
        archive = root.parent.parent / "CAFUC2.zip"
    if not archive.is_file():
        return {"status": "archive absent", "published_md5": ARCHIVE_MD5}
    with archive.open("rb") as stream:
        actual = hashlib.file_digest(stream, "md5").hexdigest()
    if actual != ARCHIVE_MD5:
        raise ValueError("Local CAFUC2 archive does not match Zenodo MD5")
    with ZipFile(archive) as content:
        names = content.namelist()
        for path in files:
            suffix = "/" + path.relative_to(root).as_posix()
            matches = [name for name in names if ("/" + name).endswith(suffix)]
            if len(matches) != 1:
                raise ValueError(f"Archive path mismatch: {path}")
            with path.open("rb") as stream, content.open(matches[0]) as archived:
                if hashlib.file_digest(stream, "sha256").digest() != hashlib.file_digest(archived, "sha256").digest():
                    raise ValueError(f"Extracted file mismatch: {path}")
    return {"status": "verified archive and files", "md5": actual, "files": len(files)}


def describe(values):
    if not len(values):
        return None
    p = np.percentile(values, [0, 10, 50, 90, 100]).round(4).tolist()
    return dict(zip(("min", "p10", "median", "p90", "max"), p))


def prepare(root, output, smoke=False):
    cache = output / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    (output / "reports").mkdir(exist_ok=True)
    normals = sorted(root.glob("normal_data/*/*.csv"))
    split = split_groups((f"{p.parent.name}/{p.stem}" for p in normals), smoke=smoke)
    candidates = []
    metadata = []
    for dirname, kind in KINDS.items():
        for path in sorted((root / "abnormal_data" / dirname).rglob("*.csv")):
            if re.fullmatch(r"(?:cleaned_)?\d+", path.stem):
                candidates.append((path, kind))
            elif path.name in {"cleaned_anomaly_segments.csv", "cleaned_cht_drop_segments.csv",
                               "anomaly_segments_engine.csv"}:
                metadata.append(path)
            else:
                raise ValueError(f"Unrecognized CAFUC2 file: {path}")
    verified = {"status": "skipped for smoke run"} if smoke else verify_archive(
        root, normals + [p for p, _ in candidates] + metadata)
    by_trace = {}
    baseline = {}
    manifest = []
    audit = []

    def save(path, x, y, group, kind, family):
        index = len(manifest)
        manifest.append({"id": index, "path": path.relative_to(root).as_posix(), "group": group,
                         "split": split[group], "kind": kind, "family": family, "rows": len(y)})
        np.savez(cache / f"flight_{index}.npz", x=x, y=y)

    for path in normals:
        group = f"{path.parent.name}/{path.stem}"
        x, y, trace = read_flight(path, 0)
        if trace in by_trace:
            raise ValueError("Duplicate source trajectory")
        by_trace[trace] = group
        if group in split:
            baseline[group] = x
            save(path, x, y, group, 0, "baseline")

    for path, kind in candidates:
        x, y, trace = read_flight(path, kind)
        group = by_trace.get(trace)
        if group is None or path.parent.name != f"clean_data_{group.split('/')[0]}":
            raise ValueError(f"Unresolved source flight for {path}")
        if group not in split:
            continue
        if not y.any():
            raise ValueError(f"Anomaly variant with no positive labels: {path}")
        family = "throttle" if kind == 1 else ("thermal_drop" if path.stem.startswith("cleaned_") else "thermal_rise")
        original = baseline[group]
        delta = x - original
        active = y > 0
        changed = ~np.isclose(x, original, rtol=0, atol=1e-7, equal_nan=True)
        jitter = np.abs(np.diff(x, axis=0, prepend=x[[0]]))
        baseline_jitter = np.abs(np.diff(original, axis=0, prepend=original[[0]]))
        events = intervals(active)
        boundaries = np.unique(events.ravel())
        boundaries = boundaries[(boundaries > 0) & (boundaries < len(y))]
        off_grid = np.isfinite(x) & (np.abs(x * SCALE - np.round(x * SCALE)) > 1e-6)
        orig_off_grid = np.isfinite(original) & (np.abs(original * SCALE - np.round(original * SCALE)) > 1e-6)
        audit.append({"family": family, "rows": len(y), "active_rows": int(active.sum()),
                      "durations": (events[:, 1] - events[:, 0]).tolist(),
                      "sensors": {sensor: {"changed_active": int(changed[active, i].sum()),
                                           "changed_outside": int(changed[~active, i].sum()),
                                           "missing_mismatch": int((~np.isfinite(x[:, i]) != ~np.isfinite(original[:, i])).sum()),
                                           "off_grid_active_pct": float(off_grid[active, i].mean() * 100),
                                           "paired_off_grid_pct": float(orig_off_grid[active, i].mean() * 100),
                                           "delta": describe(delta[active & changed[:, i] & np.isfinite(delta[:, i]), i]),
                                           "boundary_step": describe(jitter[boundaries, i][np.isfinite(jitter[boundaries, i])]),
                                           "paired_boundary_step": describe(baseline_jitter[boundaries, i][np.isfinite(baseline_jitter[boundaries, i])])}
                                  for i, sensor in enumerate(SENSORS)}})
        save(path, x, y, group, kind, family)

    table = pd.DataFrame(manifest)
    verify_manifest(table)
    table.to_csv(output / "reports/split_manifest.csv", index=False)
    info = {"archive": verified, "sampling_hz": 1, "timestamp_column": None,
            "source_groups": table.groupby("split").group.nunique().to_dict(),
            "variants": table.family.value_counts().to_dict(), "trace_columns": TRACE,
            "metadata": {p.relative_to(root).as_posix(): {"rows": len(pd.read_csv(p)),
                         "columns": pd.read_csv(p, nrows=0).columns.tolist()} for p in metadata},
            "missing_baseline": dict(zip(SENSORS, np.sum([(~np.isfinite(x)).sum(axis=0)
                                                         for x in baseline.values()], axis=0).tolist())),
            "injections": audit}
    (output / "reports/dataset_audit.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Prepared {len(table)} variants, {table.group.nunique()} source flights, {table.rows.sum():,} rows", flush=True)
    return table


def verify_manifest(table):
    if table.empty or table.groupby("group").split.nunique().max() != 1:
        raise ValueError("Source flight crosses partitions or manifest is empty")
    if set(table.split) != {"train", "validation", "test"}:
        raise ValueError("Expected all three partitions")
    for group, variants in table.groupby("group"):
        if set(variants.family) != {"baseline", "throttle", "thermal_drop", "thermal_rise"} or len(variants) != 4:
            raise ValueError(f"Incomplete or duplicate paired variants for {group}")


def load_flight(output, flight_id):
    with np.load(output / "cache" / f"flight_{flight_id}.npz", allow_pickle=False) as data:
        return data["x"], data["y"]




def load_labels(output, flight_id):
    with np.load(output / "cache" / f"flight_{flight_id}.npz", allow_pickle=False) as data:
        return data["y"]

