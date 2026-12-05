"""Matched perturbation experiments and time-block feature importance."""

import numpy as np

from .advanced import F3, extract, on_v1_population, public_probs
from .alarm import Policy, decide
from .data import SEED, load_flight
from .physics import eligible
from .selection import Fold

NOISE_LEVELS = {
    "lower_noise": np.array([2, .02, .1, .1, .1, .1]),
    "V1_noise": np.array([20, .1, .5, .5, .5, .5]),
}


def subset_ids(table):
    val = table[table.split == "validation"].copy()
    val["aircraft"] = val.group.str.split("/").str[0]
    normals = val[val.kind == 0].copy()
    normals["distance"] = (normals.rows - normals.groupby("aircraft").rows.transform("median")).abs()
    groups = normals.sort_values(["distance","group"]).drop_duplicates("aircraft").group.to_list()
    return groups, val[val.group.isin(groups)].id.to_numpy()


def permuted(raw, columns, rng, width=60):
    """Reorder intact time blocks within quartiles of untouched operating controls."""
    x = raw.copy()
    n = len(raw) // width
    if n < 2:
        return x, 0
    blocks = x[:n*width].reshape(n, width, x.shape[1])
    controls = [i for i in (0,1) if i not in columns]
    if not controls:
        controls = [2,3,4,5]
    summary = np.nanmedian(blocks[..., controls], axis=(1,2))
    ranking = np.argsort(summary)
    target = np.arange(n)
    finite = np.isfinite(blocks[..., columns]).all(axis=(1,2))
    for stratum in np.array_split(ranking, 4):
        group = stratum[finite[stratum]]
        if len(group) > 1:
            target[group] = np.roll(rng.permutation(group), 1)
            # Assign permutation on shuffled destinations to avoid fixed points.
            shuffled = rng.permutation(group)
            target[shuffled] = np.roll(shuffled, 1)
    original = raw[:n*width].reshape(n, width, x.shape[1])
    blocks[..., columns] = original[target][..., columns]
    return x, int((target != np.arange(n)).sum())


def stress(v1, table, data, artifacts, include_blocks):
    groups, ids = subset_ids(table)
    use = np.isin(data["flight"], ids)
    subset = {k: data[k][use] for k in ("y", "flight", "row")}
    fold = Fold(v1, table, subset)
    cols = {"permute_RPM": [0], "permute_fuel": [1], "permute_CHT": [2,3,4,5], "permute_RPM_and_fuel": [0,1]}
    variants = ["clean", *NOISE_LEVELS] + (list(cols) if include_blocks else [])
    reports = {}
    boundaries = np.flatnonzero(np.r_[True, np.diff(subset["flight"]) != 0, True])
    for name, artifact in artifacts.items():
        output = {}
        for i, variant in enumerate(variants):
            rng = np.random.default_rng(SEED + i)
            probs = []
            count_blocks = 0
            for start, stop in zip(boundaries[:-1], boundaries[1:]):
                identity = subset["flight"][start]
                raw, _ = load_flight(v1, identity)
                if variant in NOISE_LEVELS:
                    raw = raw + rng.normal(size=raw.shape)*NOISE_LEVELS[variant]
                if variant in cols:
                    raw, changed = permuted(raw, cols[variant], rng)
                    count_blocks += changed
                cfg = artifact["configuration"]
                matrix = extract(raw, artifact["coefficients"], cfg=="F4")[0][subset["row"][start:stop]]
                if not eligible(matrix[:, :F3]).all():
                    raise ValueError("Stress experiment changed scored population")
                probs.append(public_probs(artifact["classifier"], on_v1_population(matrix)[:, :artifact["width"]]))
            policy = Policy(**artifact.get("policy", {"argmax": True}))
            scores = fold.score(decide(np.concatenate(probs), fold.starts, policy), True)
            output[variant] = {"scores": scores, "permuted_blocks": count_blocks}
        reports[name] = output
    return {"source_groups": groups, "rows": len(subset["y"]), "noise_sd": {k: v.tolist() for k,v in NOISE_LEVELS.items()},
            "block_seconds": 60, "models": reports}

