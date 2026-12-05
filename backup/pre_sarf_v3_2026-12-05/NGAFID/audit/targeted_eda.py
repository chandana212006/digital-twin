"""Run with python -B audit/targeted_eda.py. Outputs are derived from read-only inputs."""
import hashlib
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.compute as pc
import pyarrow.parquet as pq
import scipy


from dataset_audit import FULL, ROOT, OUT, ID, STEP, TARGETS, Distribution, serialize_numpy

CATEGORIES = {
    "engine idle/rpm issue": (378, "Idle/RPM"),
    "engine/propeller overspeed or damage": (363, "Overspeed/propeller"),
    "cylinder head/exhaust gas temperature issue": (153, "CHT/EGT"),
    "oil leak/pressure issue": (130, "Oil leak/pressure"),
}
COLS = [ID, STEP, "cluster", *TARGETS]
CODES = ["rpm", "cht1", "cht2", "cht3", "cht4", "oil"]
CACHE = ROOT / "data/derived/targeted_telemetry.parquet"
PLOTS = OUT / "plots"
PHASES = ["before", "same", "after"]
RSS = []


def memory():
    try:
        import psutil
    except ImportError:
        return
    info = psutil.Process().memory_info()
    RSS.append(getattr(info, "peak_wset", info.rss))


def extract(header):
    source = FULL / "one_parq"
    meta = pq.read_metadata(source / "_metadata")
    idx = meta.schema.names.index(ID)
    keys = np.sort(header.index.to_numpy(dtype=np.int64))
    predicate = ds.field(ID).isin(pa.array(keys))
    selected = {}
    prune_available = True
    for i in range(meta.num_row_groups):
        column = meta.row_group(i).column(idx)
        name = Path(column.file_path)
        if name.name != column.file_path or not name.match("part.*.parquet"):
            raise ValueError(f"Unexpected partition name {column.file_path}")
        path = source / name
        stat = column.statistics
        if stat is None or not stat.has_min_max:
            prune_available = False
            selected[path] = None
            continue
        if np.searchsorted(keys, stat.min) < np.searchsorted(keys, stat.max, side="right"):
            if path not in selected:
                selected[path] = 0
            if selected[path] is not None:
                selected[path] += 1
    if not prune_available:
        selected = dict.fromkeys(source.glob("part.*.parquet"))
    fragments = {Path(f.path): f for f in ds.dataset(
        [str(p) for p in selected], format="parquet").get_fragments()}
    # Retain only the extracted cohort in memory, one projected batch at a time.
    # A fragment can contain out-of-order timesteps. Consolidate each ID before writing.
    target = {int(key): [] for key in keys}
    for path in selected:
        scanner = ds.Scanner.from_fragment(fragments[path], columns=COLS,
                                           filter=predicate, batch_size=65536)
        for batch in scanner.to_batches():
            if batch.num_rows:
                key_series = pd.Series(batch.column(0).to_numpy())
                for key, positions in key_series.groupby(key_series, sort=False).indices.items():
                    target[int(key)].append(batch.take(pa.array(positions)))
        memory()
    counts = {key: sum(len(part) for part in chunks) for key, chunks in target.items()}
    mismatches = {key: (n, int(header.at[key, "flight_length"])) for key, n in counts.items()
                  if n != header.at[key, "flight_length"]}
    if mismatches:
        raise ValueError(f"Extraction mismatches (first 10): {list(mismatches.items())[:10]}")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    tmp = CACHE.with_suffix(".parquet.tmp")
    backwards = {}
    writer = None
    try:
        for key, chunks in target.items():
            table = pa.Table.from_batches(chunks).replace_schema_metadata(None)
            steps = table[STEP].to_numpy()
            backwards[key] = int((np.diff(steps) < 0).sum())
            table = table.take(pa.array(np.argsort(steps, kind="stable")))
            for col, value in header.loc[key].items():
                scalar = pa.scalar(None if pd.isna(value) else value,
                                   type=pa.string() if col == "hierarchy" else None)
                table = table.append_column(col, pa.repeat(scalar, len(table)))
            if writer is None:
                writer = pq.ParquetWriter(tmp, table.schema, compression="zstd")
            writer.write_table(table)
            chunks.clear()
            memory()
    finally:
        if writer:
            writer.close()
    tmp.replace(CACHE)
    return backwards, dict(total_groups=meta.num_row_groups, source_rows=meta.num_rows,
                           total_partitions=len({meta.row_group(i).column(idx).file_path
                                                 for i in range(meta.num_row_groups)}),
                           files_scanned=[p.name for p in selected],
                           candidate_groups=sum(n or 0 for n in selected.values()) if prune_available else None,
                           range_pruning_available=prune_available,
                           rows=sum(counts.values()), flights=len(counts), cache_bytes=CACHE.stat().st_size)


def corr(x, y, gate=None):
    valid = np.isfinite(x) & np.isfinite(y)
    if gate is not None:
        valid &= gate
    x, y = x[valid], y[valid]
    if len(x) < 30 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def max_run(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return int((edges[1::2] - edges[::2]).max(initial=0))


def avg(values):
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else np.nan


def describe_sensor(record, code, x, rpm, timestep):
    finite = np.isfinite(x)
    valid = x[finite]
    record[f"{code}_missing"] = int(np.isnan(x).sum())
    record[f"{code}_inf"] = int(np.isinf(x).sum())
    record[f"{code}_negative"] = int((x < 0).sum())
    record[f"{code}_zero"] = int((x == 0).sum())
    record[f"{code}_negative_at_zero_rpm"] = int(((x < 0) & (rpm == 0)).sum())
    record[f"{code}_negative_at_positive_rpm"] = int(((x < 0) & (rpm > 0)).sum())
    record[f"{code}_longest_missing_rows"] = max_run(~finite)
    record[f"{code}_interior_nonfinite"] = int((~finite[np.flatnonzero(finite)[0]:
                                                         np.flatnonzero(finite)[-1]+1]).sum()) if len(valid) else 0
    if not len(valid):
        return
    for name, value in dict(min=valid.min(), max=valid.max(), mean=valid.mean(),
                            median=np.median(valid), sd=valid.std(),
                            p01=np.percentile(valid, 1), p99=np.percentile(valid, 99)).items():
        record[f"{code}_{name}"] = float(value)
    record[f"{code}_off_median"] = median_where(x, rpm == 0)
    record[f"{code}_low_median"] = median_where(x, (rpm > 0) & (rpm < 1200))
    record[f"{code}_mid_median"] = median_where(x, (rpm >= 1200) & (rpm < 2200))
    record[f"{code}_high_median"] = median_where(x, rpm >= 2200)
    increments = np.diff(x)
    continuous = np.diff(timestep) == 1
    changes = increments[continuous & np.isfinite(increments)]
    if len(changes):
        record[f"{code}_abs_change_p95"] = float(np.percentile(abs(changes), 95))
    if len(valid) >= 30 and np.ptp(timestep[finite]):
        record[f"{code}_ols_slope_per_min"] = float(np.polyfit(timestep[finite], valid, 1)[0]*60)
    series = pd.Series(np.where(finite, x, np.nan))
    blocks = pd.Series(np.r_[False, ~continuous]).cumsum()
    for _, part in series.groupby(blocks):
        rolling = part.rolling(60, min_periods=60)
        if len(part) >= 60:
            means = rolling.mean().to_numpy()
            sds = rolling.std(ddof=0).to_numpy()
            record.setdefault(f"_roll_{code}", []).append((means, sds))
    if f"_roll_{code}" in record:
        parts = record.pop(f"_roll_{code}")
        means, sds = [np.concatenate([part[i] for part in parts]) for i in range(2)]
        record[f"{code}_rolling60_mean_median"] = median_where(means, np.isfinite(means), 1)
        record[f"{code}_rolling60_sd_median"] = median_where(sds, np.isfinite(sds), 1)
        limit = np.percentile(valid, 95)
        record[f"{code}_persistent_upper_run_rows"] = max(max_run(a > limit) for a, _ in parts)


def median_where(x, gate, minimum=30):
    values = x[gate & np.isfinite(x)]
    return float(np.median(values)) if len(values) >= minimum else np.nan


def fingerprints(values, timestep, key, full_hashes, windows):
    # Canonicalize nonfinite NaNs and signed zero, retaining infinities.
    canonical = np.ascontiguousarray(values.copy(), dtype="<f8")
    canonical[np.isnan(canonical)] = np.nan
    canonical[canonical == 0] = 0
    full = hashlib.sha256(canonical.tobytes() + np.diff(timestep).astype("<i8").tobytes()).hexdigest()
    full_hashes.setdefault(full, []).append(key)
    # Content-based anchors allow exact matching even for traces shifted in time.
    row_hash = pd.util.hash_array(canonical[:, 0])
    valid = np.isfinite(canonical).sum(axis=1) >= 3
    for i in np.flatnonzero((row_hash % 127 == 0) & valid & (canonical[:, 0] >= 1200)):
        j = i + 120
        if j <= len(canonical) and np.all(np.diff(timestep[i:j]) == 1) and np.unique(canonical[i:j, 0]).size >= 20:
            digest = hashlib.sha256(canonical[i:j].tobytes()).digest()
            windows.setdefault(digest, set()).add(key)


def analyze(backwards):
    parquet = pq.ParquetFile(CACHE)
    records, samples, traces = [], {}, {}
    distributions, full_hashes, windows = {}, {}, {}
    cluster_by_label = {}
    for rg in range(parquet.num_row_groups):
        table = parquet.read_row_group(rg)
        frame = table.to_pandas(ignore_metadata=True)
        key, label, phase, offset = frame[[ID, "label", "before_after", "date_diff"]].iloc[0]
        cluster = sorted(frame.cluster.dropna().unique())
        cluster_by_label.setdefault(label, set()).update(cluster)
        timestep = frame[STEP].to_numpy()
        values = frame[TARGETS].to_numpy()
        rpm, oil = values[:, 0], values[:, 5]
        cylinders = values[:, 1:5]
        good = np.isfinite(cylinders)
        all4 = good.all(axis=1)
        means = np.full(len(frame), np.nan)
        maxima = means.copy()
        imbalance = means.copy()
        means[all4] = cylinders[all4].mean(axis=1)
        maxima[all4] = cylinders[all4].max(axis=1)
        imbalance[all4] = np.ptp(cylinders[all4], axis=1)
        observed_mean = np.divide(np.where(good, cylinders, 0).sum(axis=1), good.sum(axis=1),
                                  out=np.full(len(frame), np.nan), where=good.any(axis=1))
        steps = np.unique(timestep)
        transient = np.r_[False, (np.diff(timestep) == 1) & (abs(np.diff(rpm)) >= 100)]
        record = {ID: key, "label": label, "phase": phase, "date_diff": offset,
                  "rows": len(frame), "span_s": int(steps[-1]-steps[0]),
                  "start_step": int(steps[0]), "missing_steps": int(steps[-1]-steps[0]+1-len(steps)),
                  "repeated_steps": len(frame)-len(steps), "exact_duplicate_rows": int(frame.duplicated().sum()),
                  "storage_backsteps": backwards[key], "cluster_count": len(cluster),
                  "cluster": "|".join(cluster), "cht_channels": int(good.any(axis=0).sum()),
                  "complete_cht_fraction": float(all4.mean()),
                  "rpm_off_fraction": avg(np.where(np.isfinite(rpm), rpm == 0, np.nan)),
                  "rpm_low_fraction": avg(np.where(np.isfinite(rpm), (rpm > 0) & (rpm < 1200), np.nan)),
                  "rpm_high_fraction": avg(np.where(np.isfinite(rpm), rpm >= 2200, np.nan)),
                  "rpm_transient_fraction": avg(np.where(np.isfinite(rpm), transient, np.nan)),
                  "rpm_running_steady_median": median_where(rpm, (rpm > 0) & ~transient),
                  "cht_observed_mean_median": median_where(observed_mean, np.isfinite(observed_mean)),
                  "cht_complete_mean_median": median_where(means, all4),
                  "cht_complete_max_median": median_where(maxima, all4),
                  "cht_complete_spread_median": median_where(imbalance, all4),
                  "cht_high_mean_median": median_where(means, all4 & (rpm >= 2200)),
                  "oil_high_steady_median": median_where(oil, (rpm >= 2200) & ~transient),
                  "cht1_high_steady_median": median_where(values[:, 1], (rpm >= 2200) & ~transient)}
        if label not in distributions:
            distributions[label] = {col: Distribution() for col in TARGETS}
        pooled = distributions[label]
        for j, (code, col) in enumerate(zip(CODES, TARGETS)):
            x = values[:, j]
            nulls = table[col].null_count
            pooled[col].add(x, nulls)
            describe_sensor(record, code, x, rpm, timestep)
        for i in range(6):
            for j in range(i+1, 6):
                record[f"corr_{CODES[i]}_{CODES[j]}"] = corr(values[:, i], values[:, j])
        for a in range(4):
            for b in range(a+1, 4):
                record[f"cht{a+1}_minus_cht{b+1}_median"] = median_where(
                    cylinders[:, a] - cylinders[:, b], np.ones(len(frame), dtype=bool))
        record["corr_cht_mean_oil"] = corr(means, oil)
        # Correlate one-second changes, with future CHT change as positive lag.
        contiguous = np.diff(timestep) == 1
        dr = np.where(contiguous, np.diff(rpm), np.nan)
        dc = np.where(contiguous, np.diff(values[:, 1]), np.nan)
        for lag in (0, 10, 30, 60):
            if lag >= len(dr):
                record[f"lag_cht1_delta_{lag}s"] = np.nan
            elif lag:
                segment = np.r_[0, np.cumsum(~contiguous)][1:]
                record[f"lag_cht1_delta_{lag}s"] = corr(dr[:-lag], dc[lag:], segment[:-lag]==segment[lag:])
            else:
                record[f"lag_cht1_delta_{lag}s"] = corr(dr, dc)
        fingerprints(values, timestep, key, full_hashes, windows)
        # Equal per-flight cap for scatter plots, selected deterministically in time.
        pick = np.linspace(0, len(frame)-1, min(len(frame), 40), dtype=int)
        samples.setdefault(label, []).append(values[pick])
        if all4.mean() >= .9 and len(frame) >= 900:
            previous = traces.get((label, phase))
            # Representative around a one-hour recording with strong channel coverage.
            rank = (abs(len(frame)-3600), int(key))
            if previous is None or rank < previous[0]:
                traces[label, phase] = (rank, timestep.copy(), values.copy())
        records.append(record)
        if rg % 100 == 0:
            memory()
    results = pd.DataFrame(records)
    overlaps = sorted({(a,b) for ids in windows.values() if len(ids)>1
                       for a in ids for b in ids if a<b})
    labels = results.set_index(ID)[["label","phase"]].to_dict("index")
    duplicates = [ids for ids in full_hashes.values() if len(ids)>1]
    leakage = dict(exact_trace_groups=duplicates, overlap_pairs=overlaps,
                   cross_phase_overlap_pairs=sum(labels[a]["phase"]!=labels[b]["phase"] for a,b in overlaps),
                   cross_category_overlap_pairs=sum(labels[a]["label"]!=labels[b]["label"] for a,b in overlaps))
    pooled = {label:{col:acc.summary() if acc.counts else dict(acc.quality,finite=0)
                    for col,acc in channels.items()} for label,channels in distributions.items()}
    return results, pooled, samples, traces, leakage, {k: sorted(v) for k,v in cluster_by_label.items()}


def delta(x, y):
    y = np.sort(y)
    return float((np.searchsorted(y, x, side="left") +
                  np.searchsorted(y, x, side="right") - len(y)).sum()/(len(x)*len(y)))


def tests(flights):
    rng = np.random.default_rng(20261205)
    metrics = [f"{code}_{stat}" for code in CODES for stat in
               ("median", "high_median", "rolling60_sd_median", "abs_change_p95", "ols_slope_per_min")]
    metrics += ["span_s","rpm_off_fraction","rpm_low_fraction","rpm_high_fraction","rpm_transient_fraction",
                "rpm_running_steady_median","oil_high_steady_median","cht1_high_steady_median","cht_high_mean_median",
                "cht_complete_mean_median","cht_complete_max_median","cht_complete_spread_median",
                "cht_observed_mean_median","corr_rpm_cht1","corr_rpm_oil","corr_cht_mean_oil"]
    output = {}
    for label, data in flights.groupby("label"):
        out = {}
        for col in metrics:
            row = {}
            for phase in PHASES:
                values = data.loc[data.phase.eq(phase), col].dropna().to_numpy()
                row[phase] = dict(n=len(values), median=float(np.median(values)) if len(values) else None)
            x = data.loc[data.phase.eq("before"), col].dropna().to_numpy()
            y = data.loc[data.phase.eq("after"), col].dropna().to_numpy()
            if min(len(x),len(y)) >= 5:
                boot = [delta(rng.choice(x,len(x)),rng.choice(y,len(y))) for _ in range(750)]
                row["delta"] = delta(x,y)
                row["ci95"] = np.percentile(boot,[2.5,97.5]).tolist()
            out[col] = row
        output[label] = out
    return output


def box(ax, series, labels, ylabel, title, showfliers=False):
    valid = [(np.asarray(v), label) for v,label in zip(series, labels) if len(v)]
    if valid:
        values, names = zip(*valid)
        ax.boxplot(values, showfliers=showfliers)
        ax.set_xticks(range(1,len(names)+1),[f"{n}\nn={len(v)}" for n,v in zip(names,values)],
                      rotation=22, ha="right", fontsize=8)
    ax.set(ylabel=ylabel,title=title)
    ax.grid(axis="y",alpha=.25)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(PLOTS / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plots(flights, samples, traces):
    PLOTS.mkdir(exist_ok=True)
    labels = list(CATEGORIES)
    short = [CATEGORIES[x][1] for x in labels]
    units = ["rev/min", *["native units, unverified"]*5]
    fig, axs = plt.subplots(2,3,figsize=(13,8))
    for ax, col, code, unit in zip(axs.flat,TARGETS,CODES,units):
        box(ax,[flights.loc[flights.label.eq(label),f"{code}_median"].dropna() for label in labels],
            short,unit,f"{col} flight median")
    save(fig,"01_sensor_distributions.png")

    fig,axs=plt.subplots(2,2,figsize=(12,8))
    for ax,label,code in zip(axs.flat,labels,["rpm","rpm","cht1","oil"]):
        subset=flights.loc[flights.label.eq(label)]
        box(ax,[subset.loc[subset.phase.eq(p),f"{code}_median"].dropna() for p in PHASES],
            PHASES, units[CODES.index(code)],f"{CATEGORIES[label][1]} Â· {code.upper()} flight median")
    save(fig,"02_maintenance_phases.png")

    fig,axs=plt.subplots(2,4,figsize=(16,7))
    for j,label in enumerate(labels):
        vals=np.concatenate(samples[label])
        for i,(col,unit) in enumerate([("E1 CHT1",units[1]),("E1 OilP",units[5])]):
            k=TARGETS.index(col)
            keep=np.isfinite(vals[:,0]) & np.isfinite(vals[:,k])
            ax=axs[i,j]
            ax.scatter(vals[keep,0],vals[keep,k],s=2,alpha=.13,rasterized=True)
            ax.set(xlabel="RPM (rev/min)",ylabel=f"{col} ({unit})",
                   title=f"{short[j]}\n{keep.sum():,} pairs Â· {len(samples[label])} flights")
    save(fig,"03_rpm_relationships.png")

    fig,axs=plt.subplots(3,2,figsize=(12,8),sharex="col")
    label=labels[2]
    for j,phase in enumerate(["before","after"]):
        trace=traces.get((label,phase))
        if trace:
            rank,t,v=trace
            for col in range(6):
                i=0 if col==0 else 2 if col==5 else 1
                axs[i,j].plot(t/60,v[:,col],lw=.7,label=TARGETS[col])
            axs[0,j].set_title(f"{short[2]} {phase}, ID {rank[1]}\n1 flight, {len(t):,} samples")
            axs[1,j].legend(fontsize=7,ncol=2)
        for i,ylabel in enumerate(["RPM (rev/min)","CHT (native units)","Oil pressure (native units)"]):
            axs[i,j].set_ylabel(ylabel)
        axs[2,j].set_xlabel("Nominal minutes since first sample")
    save(fig,"04_representative_traces.png")

    fig,axs=plt.subplots(2,2,figsize=(11,10),layout="constrained")
    for ax,label in zip(axs.flat,labels):
        sub=flights.loc[flights.label.eq(label)]
        mat=np.eye(6)
        for i in range(6):
            for j in range(i+1,6):
                values=sub[f"corr_{CODES[i]}_{CODES[j]}"].dropna()
                mat[i,j]=mat[j,i]=values.median()
                for a,b in [(i,j),(j,i)]:
                    ax.text(b,a,f"{mat[a,b]:.2f}\n{len(values)}",ha="center",va="center",fontsize=7)
        im=ax.imshow(mat,vmin=-1,vmax=1,cmap="coolwarm")
        ax.set_xticks(range(6),CODES); ax.set_yticks(range(6),CODES)
        ax.set_title(f"{CATEGORIES[label][1]} Â· {len(sub)} flights")
    fig.colorbar(im,ax=axs,label="Median within-flight Pearson r; cell counts are flights")
    fig.savefig(PLOTS/"05_correlation_matrices.png",dpi=150)
    plt.close(fig)

    fig,axs=plt.subplots(1,2,figsize=(13,5))
    box(axs[0],[flights.loc[flights.label.eq(label),"cht_complete_spread_median"].dropna() for label in labels],
        short,"CHT difference (native units)","Median per-flight maxâˆ’min across all 4 cylinders")
    for label in labels:
        sub=flights.loc[flights.label.eq(label)]
        axs[1].hist(1-sub.complete_cht_fraction,bins=np.linspace(0,1,21),histtype="step",
                    label=f"{CATEGORIES[label][1]} (n={len(sub)})")
    axs[1].set(xlabel="Fraction of samples missing â‰¥1 CHT channel",ylabel="Flights",title="Incomplete CHT coverage")
    axs[1].legend(fontsize=8)
    save(fig,"06_cylinder_spread_missingness.png")
def sensitivity(flights):
    """Compare contrasts on fixed-duration and same-flight RPM subsets."""
    output = {}
    for label, code in zip(CATEGORIES, ["rpm", "rpm", "cht1", "oil"]):
        cohort = flights.loc[flights.label.eq(label)]
        raw = f"{code}_median"
        high = f"{code}_high_median"
        consistent = cohort.dropna(subset=[raw, high])
        band = cohort.loc[cohort.span_s.between(1800,5400)]
        output[label] = {}
        for name, group, metric in [
            ("full", cohort, raw), ("duration_30_to_90_min", band, raw),
            ("same_flights_unstratified", consistent, raw), ("same_flights_high_rpm", consistent, high)
        ]:
            before = group.loc[group.phase.eq("before"), metric].dropna()
            after = group.loc[group.phase.eq("after"), metric].dropna()
            output[label][name] = dict(before=len(before), after=len(after),
                                       delta=delta(before,after) if len(before)*len(after) else None)
    return output


def mdtable(headers, rows):
    return "\n".join(["| "+" | ".join(headers)+" |","| "+" | ".join(["---"]*len(headers))+" |",
                      *["| "+" | ".join(map(str,row))+" |" for row in rows]])


def f(value, decimals=2):
    return f"{value:,.{decimals}f}" if value is not None and np.isfinite(value) else "â€”"


def make_report(flights, z):
    ext, tests = z["extraction"], z["comparisons"]
    cohort, completeness, sensor_stats, temporal, relationships, effects = [], [], [], [], [], []
    all_primary = []
    for label in CATEGORIES:
        x = flights.loc[flights.label.eq(label)]
        name = CATEGORIES[label][1]
        cohort.append([label,len(x),*[sum(x.phase.eq(p)) for p in PHASES],f(x.rows.sum(),0),
                       f(x.span_s.median(),0),f(x.span_s.min(),0),f(x.span_s.max(),0)])
        coverage = x.cht_channels.value_counts()
        completeness.append([name,*[coverage.get(k,0) for k in range(5)],
                             f(x.complete_cht_fraction.median()*100,1),
                             f(x.rpm_off_fraction.median()*100,1)])
        for code,col in zip(CODES,TARGETS):
            a=z["pooled_sensor_stats"][label][col]
            missing=a["null"]+a["nan"]
            sensor_stats.append([name,col,f(100*missing/x.rows.sum(),2),f(a.get("min")),f(a.get("max")),
                                 f(a.get("mean")),f(a.get("median")),f(a.get("std_population")),
                                 f(a.get("percentiles",{}).get("1")),f(a.get("percentiles",{}).get("99")),
                                 f(x[f"{code}_negative"].sum(),0),f(x[f"{code}_negative_at_zero_rpm"].sum(),0),
                                 f(x[f"{code}_negative_at_positive_rpm"].sum(),0),
                                 f(x[f"{code}_inf"].sum(),0),f(x[f"{code}_zero"].sum(),0),
                                 f(x[f"{code}_longest_missing_rows"].max(),0),
                                 f(x[f"{code}_interior_nonfinite"].sum(),0)])
        for metric in ["rpm_median","cht1_median","cht2_median","cht3_median","cht4_median","oil_median",
                       "span_s","rpm_off_fraction","rpm_low_fraction","rpm_high_fraction","rpm_transient_fraction",
                       "rpm_running_steady_median","cht1_high_steady_median","oil_high_steady_median",
                       "cht_high_mean_median"]:
            row = tests[label].get(metric)
            if row is None:
                continue
            ci = row.get("ci95")
            effects.append([name,metric,*[f"{f(row[p]['median'])} ({row[p]['n']})" for p in PHASES],
                            f(row.get("delta")),f"[{f(ci[0])}, {f(ci[1])}]" if ci else "â€”"])
            if metric in [f"{c}_median" for c in CODES] and ci and ci[0]*ci[1]>0:
                all_primary.append((abs(row["delta"]),name,metric,row["delta"],ci))
        for metric in ["corr_rpm_cht1","corr_rpm_oil","corr_cht_mean_oil","cht1_minus_cht2_median",
                       "cht_complete_mean_median","cht_complete_max_median","cht_complete_spread_median",
                       "cht_observed_mean_median",*[f"lag_cht1_delta_{k}s" for k in [0,10,30,60]]]:
            values=x[metric].dropna()
            relationships.append([name,metric,len(values),f(values.median()),f(values.quantile(.25)),f(values.quantile(.75))])
        for metric in ["rpm_abs_change_p95","cht1_abs_change_p95","oil_abs_change_p95",
                       "cht1_ols_slope_per_min","cht1_rolling60_mean_median","cht1_rolling60_sd_median",
                       "cht1_persistent_upper_run_rows"]:
            temporal.append([name,metric,*[f"{f(v.median())} ({len(v)})" for v in
                            [x.loc[x.phase.eq(p),metric].dropna() for p in PHASES]]])
    main_signal = []
    for label,code in zip(CATEGORIES,["rpm","rpm","cht1","oil"]):
        row=tests[label][f"{code}_median"]; ci=row.get("ci95")
        main_signal.append(f"- **{CATEGORIES[label][1]}** Â· {code.upper()} Î” {f(row.get('delta'))} "
                           f"({f(ci[0])} to {f(ci[1])}, nominal 95% CI)." if ci else
                           f"- **{CATEGORIES[label][1]}** Â· insufficient finite flights for the effect interval.")
    sensitivity_rows = []
    for label, comparisons in z["sensitivity"].items():
        sensitivity_rows.append([CATEGORIES[label][1], *[
            f"{f(v['delta'])} ({v['before']}/{v['after']})" for v in comparisons.values()]])
    sensitivity_table = mdtable(
        ["Category", "Full cohort", "30â€“90 min flights",
         "High-RPM-eligible flights, all samples", "Same flights, high RPM only"], sensitivity_rows)
    temporal_effects = [
        (abs(v["delta"]), label, metric, v) for label, comparisons in tests.items()
        for metric, v in comparisons.items()
        if metric.endswith(("rolling60_sd_median", "ols_slope_per_min", "abs_change_p95"))
        and "ci95" in v and v["ci95"][0]*v["ci95"][1] > 0
    ]
    temporal_summary = "No temporal contrast had a nominal interval entirely outside zero."
    if temporal_effects:
        _, label, metric, effect = max(temporal_effects, key=lambda item: item[0])
        temporal_summary = (
            f"The largest exploratory temporal shift was {CATEGORIES[label][1]} "
            f"`{metric}`, delta {effect['delta']:+.2f} "
            f"[{effect['ci95'][0]:+.2f}, {effect['ci95'][1]:+.2f}], "
            f"{effect['before']['n']} before and {effect['after']['n']} after. "
            "This could reflect different operating trajectories or thermal behaviour."
        )
    primary_with_ci = sum(
        "ci95" in comparisons[f"{code}_median"]
        for comparisons in tests.values() for code in CODES
    )
    top = sorted(all_primary,reverse=True)[:3]
    top_text = ", ".join(f"{name} {metric} Î” {value:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]"
                         for _,name,metric,value,ci in top) or "none"
    header = f"""# AERO-TWIN Phase 2 Â· Targeted exploratory analysis

## 1. Executive summary

The extraction reconciled **{ext['flights']:,} flights and {ext['rows']:,} observations** with the released header. **{len(all_primary)} of {primary_with_ci}** raw-channel median contrasts had nominal intervals excluding zero (largest such contrasts: {top_text}). {temporal_summary} Positive Î” means the earlier cohort tends to have higher values.

{chr(10).join(main_signal)}

The available evidence supports cohort comparisons. Maintenance status, missing channel coverage, flight duration, operating regimes and inaccessible aircraft/event groups limit the inference to these cohorts. Generalizable fault identification and MALE UAV transfer remain unverified.

## 2. Data extraction verification

`_metadata` exposed {ext['total_groups']} row groups and recorded {ext['source_rows']:,} release rows. Master Index range pruning was {'available' if ext['range_pruning_available'] else 'unavailable'}. The scanner opened {len(ext['files_scanned'])} of {ext['total_partitions']} partitions. Candidate row groups after range pruning: {ext['candidate_groups']}. Exact flight-ID predicates, column projection and 65,536-row batches constrained decoding. The cache stores Zstandard-compressed rows ordered by Master Index and timestep, one flight per row group. Stable sorting preserves rows tied on timestep. Only the four authorized categories were extracted. All expected category counts matched the local header and every extracted flight matched its header length. The Arrow cache preserves source nulls and IEEE NaNs separately. [Zenodo v1](https://zenodo.org/records/6624956), [repository join and ordering](https://github.com/hyang0129/NGAFIDDATASET#data-structure), [PyArrow filters](https://arrow.apache.org/docs/python/generated/pyarrow.parquet.read_table.html), [PyArrow scanner](https://arrow.apache.org/docs/python/generated/pyarrow.dataset.Scanner.html)

{mdtable(['Exact label','Flights','Before','Same','After','Rows','Median span (s)','Min span (s)','Max span (s)'],cohort)}

## 3. Data quality findings

- Duplicate cached rows: **{flights.exact_duplicate_rows.sum():,}**. Repeated flight/timestep keys: **{flights.repeated_steps.sum():,}**. Missing timestep positions inside observed spans: **{flights.missing_steps.sum():,}**. Flights with nonzero initial timestep: **{flights.start_step.ne(0).sum():,}**. Before sorting, **{flights.storage_backsteps.gt(0).sum():,}** flights had **{flights.storage_backsteps.sum():,}** backward transitions. Relative timestep spans use nominal 1 Hz. Absolute clock gaps cannot be verified.
- Exact full six-channel trace groups: **{len(z['trace_matches']['exact_trace_groups'])}**. Exact anchored segment pairs: **{len(z['trace_matches']['overlap_pairs'])}**, including **{z['trace_matches']['cross_phase_overlap_pairs']}** across phases and **{z['trace_matches']['cross_category_overlap_pairs']}** across categories. Full fingerprints cover the six channels and relative timestep changes. The segment search hashes 120 consecutive seconds from content anchors, requires at least three finite channels at the anchor and 20 distinct RPM values in the segment, and can detect identical shifted excerpts. This limited check misses near-duplicates, non-anchored overlaps and related but nonidentical flights. Identity leakage remains possible.
- RPM = 0 is an engine-off proxy. Negative readings at positive RPM and extreme tails are quality flags. Negative CHT can also reflect units and cold conditions. The release lacks verified CHT/oil-pressure units, calibration and applicable recorder limits, so flags cannot establish physical invalidity. The run preserves all readings.
- Interior nonfinite values describe dropouts between the first and last finite readings. Longest nonfinite runs are counted in consecutive stored rows. All-missing flights are visible in coverage and are excluded from that channelâ€™s flight summaries.

{mdtable(['Category','0 CHT','1 CHT','2 CHT','3 CHT','4 CHT','Median share with all 4 (%)','Median zero-RPM share (%)'],completeness)}

## 4. Statistical findings

Pooled summaries below describe the raw finite observations, weighted by recording length. The JSON includes exact P01/P05/P25/P50/P75/P95/P99 and separate null, NaN and infinity counts. Flight-level Parquet includes finite min/max and distribution summaries, operating proxies, rates, trends, rolling statistics and coverage. CHT and oil pressure are in unverified native units. RPM is in rev/min.

{mdtable(['Category','Channel','Missing %','Min','Max','Mean','Median','SD','P01','P99','Negative','Negative at RPM=0','Negative at RPM>0','Inf','Zero','Longest nonfinite run','Interior nonfinite'],sensor_stats)}

60-sample rolling summaries require a contiguous timestep sequence and 60 finite readings. Rates use adjacent samples exactly one nominal second apart. The OLS slope is over within-flight time and reflects operating trajectory as well as any sensor drift. Persistent upper excursions count consecutive rolling averages above that flight's raw P95. They are descriptive and do not establish a fault envelope.

{mdtable(['Category','Temporal statistic (native units)','Before median (n)','Same median (n)','After median (n)'],temporal)}

## 5. Sensor relationships

Pearson correlations use at least 30 finite paired samples with variation in both channels. The analysis summarizes one correlation per flight. Lagged analysis compares first differences in RPM with future first differences in CHT1, with no timestep gap allowed between the two differences. This can identify co-movement at the tested lags. Environmental and operating changes limit interpretation as a physical thermal time constant.

{mdtable(['Category','Relationship / CHT representation','Flights','Median','P25','P75'],relationships)}

Cylinder-specific values retain location. Complete-case mean and maximum summarize thermal level, while maxâˆ’min measures imbalance. The observed-channel mean can mix different cylinders when coverage changes. Complete-case summaries have smaller denominators, shown above. Pairwise cylinder differences are provided for all six pairs in the flight-level file. No representation was finalized.

## 6. Maintenance-category comparisons

Each observation in these comparisons is one flight summary. Cliffâ€™s Î” is the probability a randomly drawn before-flight summary exceeds an after-flight summary minus the reverse probability, with ties contributing zero. Nominal 95% percentile intervals use 750 independent-flight bootstrap replicates (seed 20261205), requiring at least 5 flights per group. There is no multiplicity correction. Unknown event and aircraft grouping can make intervals too narrow. A nominal interval excluding zero is exploratory evidence of a cohort shift, with fault identification and causality still unverified.

RPM proxies were defined as zero, low (0â€“1,200 exclusive), mid (1,200â€“2,199) and high (â‰¥2,200 rev/min). An adjacent change â‰¥100 rev/min in one nominal second marks a transient. Stratified medians require at least 30 finite samples. Steady-high comparisons exclude flagged transient rows. Stratification changes which flights contribute and can only partially address operating confounding. Compare sample sizes and contrast changes directly below. Additional regime and variability contrasts are in the JSON.

The sensitivity table compares label-aligned signals. It holds the contributing flights fixed between the last two columns and separately restricts flight duration. Entries are Cliff Î” and before/after sample sizes. Effect changes indicate sensitivity to what parts of the trace are included. Aircraft, measured engine load and weather remain unobserved in these comparisons.

{sensitivity_table}

{mdtable(['Category','Metric','Before median (n)','Same median (n)','After median (n)','Cliff Î”','Nominal 95% CI'],effects)}

## 7. Scientific evidence and references

- The release documents Cessna 172 flight-school records, nominal 1 Hz sampling, channel names, and maintenance-relative labels. Table 1 verifies rotations/min for engine speed but specifies no CHT or oil-pressure units. A separate NTSB recorder report documents channels with these names in Â°F and psi for a different aircraft recording. Without source-recorder provenance or release unit metadata, those units remain hypotheses for this release. [Yang and Desell, Â§Â§3.1 and 3.5â€“3.7](https://arxiv.org/html/2210.07317#S3), [NTSB recorder report](https://data.ntsb.gov/Docket/Document/docBLOB?FileExtension=.PDF&FileName=Non-Volatile+Memory+Data+-+Report-Master.PDF&ID=40441018#page=15)
- The official example exposes `cluster` without a verified definition or linkage map. The cohort has {flights.cluster.nunique()} distinct per-flight cluster labels/combinations, and {flights.cluster_count.gt(1).sum()} flights have more than one cluster value. These observations cannot recover aircraft or event groups. The paper confirms that aircraft serials, calendar dates and maintenance text were removed. [Official Dask example](https://github.com/hyang0129/NGAFIDDATASET/blob/main/NGAFID_DATASET_DASK_EXAMPLE.ipynb), [paper privacy section](https://arxiv.org/html/2210.07317#S3.SS5)
- The full header contains **{z['baffle']['flights']:,} baffle-group flights** across **{len(z['baffle']['categories'])} exact categories** ({z['baffle']['phases']}). Their labels motivate a cooling-system CHT hypothesis. Header evidence alone cannot establish CHT coverage, temperatures or fault effects. Baffle telemetry was outside the authorized extraction scope.

## 8. ML feasibility assessment

| Objective | Evidence and sufficiency | Missing data and further evidence |
|---|---|---|
| Normal behaviour | Genuine time series, multiple operating regimes and post-maintenance reference flights support exploratory baselines. Cylinder availability varies. | Verified healthy cohorts, aircraft groups and representative UAV operating data are required for transfer. |
| Anomaly detection | Dropout, transient and between-phase differences support exploratory weak-label comparisons. | Sample-level anomaly labels and synchronized operating/ambient context are needed for fault-localization validation. |
| Fault classification | Four categories allow flight-level maintenance proxy contrasts. Effects and their uncertainty vary across sensors and regimes. | Confirmed faults, aircraft/event grouping and independent validation are required to establish classification feasibility beyond this cohort. |
| Degradation monitoring | Relative day and sequence positions describe disconnected snapshots. | Longitudinal engine identity, component exposure and degradation onset/severity are required. |
| Remaining Useful Life | A maintenance proximity proxy can be defined from release metadata. Failure-time RUL evidence is insufficient. | Verified endpoints, component histories and censoring or a justified degradation boundary are required. A validated simulator could support a separate study. |

## 9. Limitations

One flight school and one aircraft family constrain generalization to MALE UAVs. The three allowed physical parameters leave load, cooling airflow, altitude, mixture and environment unobserved. Post-maintenance status does not guarantee health. Same-period records have ambiguous repair timing. Maintenance dates describe intervention timing. The work-order labels cannot localize active faults. Flight bootstrap assumes independence and does not address unobservable clustering or multiple comparisons.

## 10. Unresolved questions

- Can the release publisher supply verified CHT and oil-pressure units and sensor calibrations?
- What generates `cluster`, and can stable aircraft, engine and work-order grouping keys be shared?
- Can operating load, verified healthy segments, fault timing and longitudinal exposure be collected?
- Do baffle-related flights show useful CHT coverage and regime-controlled thermal differences?

## Reproduction and figures

Run `python -B audit/targeted_eda.py`. Runtime **{z['runtime_s']:.1f} s** through analysis and plots. Peak memory **{f(z['peak_rss_mib'],1)} MiB** (working-set high-water mark on Windows when available). Compressed cache **{ext['cache_bytes']/2**20:.1f} MiB**. Versions are in the JSON. All plots are in [plots](plots/).

- [Sensor distributions](plots/01_sensor_distributions.png)
- [Maintenance phases](plots/02_maintenance_phases.png)
- [RPM versus CHT1 and oil pressure](plots/03_rpm_relationships.png)
- [Representative traces](plots/04_representative_traces.png)
- [Correlation matrices](plots/05_correlation_matrices.png)
- [Cylinder spread and missingness](plots/06_cylinder_spread_missingness.png)
"""
    (OUT/"targeted_eda.md").write_text(header,encoding="utf-8")


def main():
    import sys
    started=time.perf_counter()
    all_header=pd.read_csv(FULL/"flight_header.csv").set_index(ID,verify_integrity=True)
    header=all_header.loc[all_header.label.isin(CATEGORIES)].copy()
    expected={label:v[0] for label,v in CATEGORIES.items()}
    actual=header.label.value_counts().to_dict()
    if actual!=expected:
        raise ValueError(f"Header target counts differ: {actual}")
    back, ext=extract(header)
    print(f"Extracted {ext['flights']:,} flights and {ext['rows']:,} rows from {len(ext['files_scanned'])} partitions",flush=True)
    flights, pooled, samples, traces, leakage, clusters=analyze(back)
    flights_file=OUT/"flight_level_statistics.parquet"
    flights.to_parquet(flights_file,index=False,compression="zstd")
    stats=tests(flights)
    # Same four exact labels throughout, baffle totals come from header metadata only.
    baffle=all_header.loc[all_header.hierarchy.eq("baffle")]
    plots(flights,samples,traces)
    memory()
    result=dict(extraction=ext, comparisons=stats, sensitivity=sensitivity(flights), pooled_sensor_stats=pooled,
                trace_matches=leakage, cluster_values_by_category=clusters,
                baffle=dict(flights=len(baffle),categories=baffle.label.value_counts().to_dict(),
                            phases=baffle.before_after.value_counts().to_dict()),
                runtime_s=time.perf_counter()-started,peak_rss_mib=max(RSS)/2**20 if RSS else None,
                versions=dict(python=sys.version.split()[0],pandas=pd.__version__,numpy=np.__version__,
                              pyarrow=pa.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__))
    (OUT/"targeted_statistics.json").write_text(
        json.dumps(result,indent=2,allow_nan=False,default=serialize_numpy)+"\n",encoding="utf-8")
    make_report(flights,result)
    print(f"Completed in {result['runtime_s']:.1f} s. Peak working set {f(result['peak_rss_mib'],1)} MiB.",flush=True)


if __name__=="__main__":
    main()

