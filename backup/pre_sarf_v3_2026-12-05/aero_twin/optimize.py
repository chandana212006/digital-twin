"""Run bounded V2 development on V1 partitions, then freeze and assess the winner."""

import argparse
import hashlib
import importlib.metadata
import itertools
import json
import platform
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from threadpoolctl import threadpool_limits

from .advanced import (F3, SIGNED_1, SIGNED_5, SIGNED_30, ThermalDropBlend, extended_names,
                       extract, on_v1_population, public_probs)
from .alarm import Policy, decide
from .data import CLASSES, SEED, SENSORS, describe, load_flight, verify_manifest
from .physics import eligible, feature_names, fit_thermal
from .selection import Fold
from .train import scores_for

LOW_NOISE = np.array([2, .02, .1, .1, .1, .1])
V1_NOISE = np.array([20, .1, .5, .5, .5, .5])
V1_ID = "random_forest_F3"
CANDIDATES = {
    "weighted_rf_F3": ("Reweighted Random Forest", "F3", 1),
    "weighted_rf_F4": ("Reweighted Random Forest", "F4", 1),
    "extra_trees_F4": ("Extra Trees", "F4", 1),
    "hierarchical_F4": ("Hierarchical Histogram Gradient Boosting", "F4", 2),
    "noise_extra_F4": ("Noise-augmented Extra Trees", "F4", 1),
    "drop_blend_F4": ("Histogram Gradient Boosting with fall specialist", "F4", 1),
}
WEIGHTS = np.array([1., 1.1, 2.8, 1.6])


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def matrix_cache(v1, split, matrix=True):
    with np.load(v1 / "cache" / f"{split}.npz", allow_pickle=False) as source:
        return {k: source[k] for k in source.files if matrix or k != "x"}


def v1_predictions(v1, name, split):
    with np.load(v1 / "cache" / f"{name}_predictions.npz", allow_pickle=False) as cached:
        return cached["p_val" if split == "validation" else "p_test"]


def v1_checkpoint(v1, row):
    return Path(row["file"]).stem


def diagnostics(v1, cache, val, train, table, fold, coefficients, prob):
    pred = prob.argmax(axis=1)
    alarm, false, _, _ = fold.components(pred)
    labels = {"normal": fold.normal, "throttle": fold.y == 1, "thermal_rise": fold.rise, "thermal_drop": fold.drop}
    groups = {}
    for tag, mask in labels.items():
        groups[tag] = {"rows": int(mask.sum()), "probability": {c: describe(prob[mask, i]) for i, c in enumerate(CLASSES)},
                       "signed_residuals": {str(h): [describe(val["x"][mask, col]) for col in range(sl.start, sl.stop)]
                                            for h, sl in [(1, SIGNED_1), (5, SIGNED_5), (30, SIGNED_30)]}}
    by_family = {}
    for family, rows in table[table.split == "validation"].groupby("family"):
        subset = fold.normal & np.isin(fold.flight, rows.id)
        by_family[family] = {"rows": int(subset.sum()), "false_starts": int((false & subset).sum()),
                             "normal_time_under_alarm": float(alarm[subset].mean())}
    prior = np.bincount(train["y"], minlength=3)/len(train["y"])
    official = np.asarray(cache["thermal"]["split_counts"]["train"]["eligible"], dtype=float)
    official /= official.sum()
    adjusted = prob * official
    adjusted /= adjusted.sum(axis=1, keepdims=True)
    return {"validation_v1": fold.score(pred, True), "distributions": groups, "false_starts_by_variant": by_family,
            "sampled_train_prior": prior.tolist(), "eligible_train_prior": official.tolist(),
            "prior_offset_diagnostic": fold.score(adjusted.argmax(axis=1), True),
            "normal_abs_1s_change": {name: describe(np.abs(val["x"][fold.normal, i+6])) for i, name in enumerate(SENSORS)},
            "noise_sd_v1": V1_NOISE.tolist(), "noise_sd_lower": LOW_NOISE.tolist()}


def policies():
    yield Policy(argmax=True)
    for throttle, thermal in itertools.product((.30, .50, .65, .78, .88, .94), (.30, .48, .62, .76, .88)):
        yield Policy(throttle, thermal)
    for throttle, thermal in ((.50, .45), (.65, .48), (.78, .60), (.88, .70), (.94, .80)):
        for confirm, hold, gate in ((2, 0, .50), (2, 2, .65), (3, 2, .70), (1, 2, .60)):
            yield Policy(throttle, thermal, gate, confirm, hold)


def evaluate_policies(name, probabilities, fold):
    return [{"id": name, "policy": policy.as_dict(), **fold.score(decide(probabilities, fold.starts, policy))}
            for policy in policies()]


def pareto(rows):
    # Maximizing negative false alarm rate, event recall and macro F1.
    points = np.array([[-r["false_alarms_per_normal_hour"], r["event_recall"], r["macro_f1"]] for r in rows])
    return [row for row, point in zip(rows, points, strict=True)
            if not (np.all(points >= point, axis=1) & np.any(points > point, axis=1)).any()]


def choose(rows, baseline):
    # Keep events and short throttle samples visible before comparing alarm budgets.
    event_floor = baseline["event_recall"] * .85
    throttle_floor = baseline["throttle_recall"] * .65
    valid = [r for r in rows if r["event_recall"] >= event_floor and r["throttle_recall"] >= throttle_floor
             and r["normal_alarm_fraction"] <= baseline["normal_alarm_fraction"]]
    frontier = pareto(valid)
    ceiling = max(10., baseline["false_alarms_per_normal_hour"] * .5)
    within = [r for r in frontier if r["false_alarms_per_normal_hour"] <= ceiling]
    pool = within or frontier
    if not pool:
        return baseline, frontier, {"event_floor": event_floor, "throttle_floor": throttle_floor, "false_ceiling": ceiling}
    def utility(r):
        return (r["macro_f1"] * .35 + r["binary"]["f1"] * .25 + r["event_recall"] * .20
                + r["thermal_drop_recall"] * .15 - .05*min(1, r["false_alarms_per_normal_hour"]/ceiling))
    return max(pool, key=utility), frontier, {"event_floor": event_floor, "throttle_floor": throttle_floor,
                                               "false_ceiling": ceiling, "reduced_alarm_pool": bool(within)}


def thermal_folds(v1, v2, table, prior):
    fold_map = prior["thermal"]["training_residual_folds"]
    path = v2 / "cache/thermal_folds.npy"
    if not path.exists():
        normals = table[(table.split == "train") & (table.kind == 0)]
        values = [fit_thermal(load_flight(v1, r.id)[0] for r in normals.itertuples() if fold_map[r.group] != fold)[0]
                  for fold in sorted(set(fold_map.values()))]
        np.save(path, values)
    return fold_map, np.load(path, allow_pickle=False)


def features_for(v1, v2, table, split, data, coefficients, prior):
    path = v2 / "cache" / f"features_F4_{split}.npy"
    if path.exists():
        return np.load(path, mmap_mode="r", allow_pickle=False)
    target = np.lib.format.open_memmap(path.with_suffix(".partial"), mode="w+", dtype="float32",
                                       shape=(len(data["y"]), len(extended_names())))
    mapping = table.set_index("id").group.to_dict()
    fold_map, fits = thermal_folds(v1, v2, table, prior) if split == "train" else (None, None)
    limits = np.flatnonzero(np.r_[True, np.diff(data["flight"]) != 0, True])
    for start, stop in zip(limits[:-1], limits[1:]):
        identity = data["flight"][start]
        raw, _ = load_flight(v1, identity)
        coef = fits[fold_map[mapping[identity]]] if split == "train" else coefficients
        matrix = extract(raw, coef, True)[0][data["row"][start:stop]]
        if not np.allclose(matrix[:, :F3], data["x"][start:stop], rtol=1e-6, atol=1e-6):
            raise ValueError("V2 F3 prefix diverged from cached V1 features")
        target[start:stop] = on_v1_population(matrix)
    target.flush()
    del target
    path.with_suffix(".partial").replace(path)
    return np.load(path, mmap_mode="r", allow_pickle=False)


def learn(name, x, y):
    if name.startswith("weighted_rf"):
        model = RandomForestClassifier(n_estimators=64, max_depth=15, min_samples_leaf=10, max_samples=.75,
                                       random_state=SEED, n_jobs=2)
        return model.fit(x, y, sample_weight=WEIGHTS[y])
    if name.startswith("extra_trees") or name == "noise_extra_F4":
        model = ExtraTreesClassifier(n_estimators=80, max_depth=19, min_samples_leaf=8, max_features=.75,
                                     random_state=SEED, n_jobs=2)
        return model.fit(x, y, sample_weight=WEIGHTS[y])
    def booster():
        return HistGradientBoostingClassifier(max_iter=120, l2_regularization=2, max_leaf_nodes=27,
                                               min_samples_leaf=35, early_stopping=False, random_state=SEED)
    positive = y != 0
    gate = booster().fit(x, positive.astype(int), sample_weight=WEIGHTS[y])
    types = booster().fit(x[positive], y[positive]-1, sample_weight=WEIGHTS[y[positive]])
    return gate, types


def noise_training(v1, v2, table, train, prior):
    target = v2 / "cache/noise_train.npz"
    if not target.exists():
        rng = np.random.default_rng(SEED+20)
        fold_map, fits = thermal_folds(v1, v2, table, prior)
        mapping = table.set_index("id").group.to_dict()
        limits = np.flatnonzero(np.r_[True, np.diff(train["flight"]) != 0, True])
        x = []
        indices = []
        for begin, end in zip(limits[:-1], limits[1:]):
            identity = train["flight"][begin]
            raw, _ = load_flight(v1, identity)
            magnitude = LOW_NOISE if rng.random() < .75 else .45*V1_NOISE
            perturbed = raw + rng.normal(size=raw.shape) * magnitude
            coef = fits[fold_map[mapping[identity]]]
            idx = np.arange(begin, end)
            selected = idx[rng.random(len(idx)) < .50]
            if len(selected):
                matrix = extract(perturbed, coef, True)[0][train["row"][selected]]
                if not eligible(matrix[:, :F3]).all():
                    raise ValueError("Augmentation changed eligibility")
                x.append(on_v1_population(matrix))
                indices.append(selected)
        np.savez(target, x=np.concatenate(x), indices=np.concatenate(indices))
    with np.load(target, allow_pickle=False) as stored:
        return stored["x"], stored["indices"]


def additional_fits(v1, v2, val, train, xtrain, xval, table, prior):
    tags = table.set_index("id").family.to_dict()
    drops = [i for i, tag in tags.items() if tag == "thermal_drop"]
    y = train["y"].copy()
    y[(y == 2) & np.isin(train["flight"], drops)] = 3
    results = {}
    for name, (family, fset, fits) in CANDIDATES.items():
        target = v2 / "cache" / (name + ".joblib")
        path = v2 / "cache" / (name + "_vprob.npy")
        metadata = path.with_suffix(".json")
        training = train["x"] if fset == "F3" else xtrain
        x = val["x"] if fset == "F3" else xval
        if not metadata.exists():
            if not target.exists():
                start = time.perf_counter()
                if name == "drop_blend_F4":
                    base = joblib.load(v1 / "models/histogram_gradient_boosting_F3.joblib")
                    fall = y == 3
                    specialist = HistGradientBoostingClassifier(max_iter=100, l2_regularization=2,
                        max_leaf_nodes=27, min_samples_leaf=30, early_stopping=False, class_weight="balanced",
                        random_state=SEED)
                    specialist.fit(training, fall.astype(int))
                    model = ThermalDropBlend(base, specialist)
                elif name == "noise_extra_F4":
                    augmented, indices = noise_training(v1, v2, table, train, prior)
                    start = time.perf_counter()
                    model = learn(name, np.concatenate((training, augmented)), np.r_[y, y[indices]])
                else:
                    model = learn(name, training, y)
                training_seconds = time.perf_counter() - start
                joblib.dump((model, training_seconds), target, compress=2)
            else:
                model, training_seconds = joblib.load(target)
            start = time.perf_counter()
            prob = public_probs(model, x).astype(np.float32)
            batch = (time.perf_counter() - start)*1e6/len(prob)
            np.save(path, prob)
            save(metadata, {"family": family, "features": fset, "train_s": training_seconds,
                            "validation_batch_us_per_row": batch, "size_bytes": target.stat().st_size, "fits": fits})
            print(f"{name}: {training_seconds:.1f}s", flush=True)
        results[name] = load(metadata)
    return results


def package(v1, v2, choice, models, coefficients, prior):
    name = choice["id"]
    model_dir = v2 / "models/final"
    model_dir.mkdir(parents=True, exist_ok=True)
    if name in CANDIDATES:
        classifier, _ = joblib.load(v2 / "cache" / (name+".joblib"))
    else:
        classifier = joblib.load(v1 / "models" / models[name]["file"])
    meta = models[name]
    extended = meta["features"] == "F4"
    width = len(extended_names()) if extended else len(feature_names()) if meta["features"] == "F3" else meta["width"]
    ordered_names = (extended_names() if extended else feature_names())[:width]
    artifact = {"classifier": classifier, "coefficients": coefficients, "configuration": meta["features"],
                "width": width, "classes": CLASSES, "feature_names": ordered_names, "policy": choice["policy"],
                "version": "V2", "sampling_hz": 1, "warmup_s": 30}
    joblib.dump(artifact, model_dir / "aero_twin.joblib", compress=3)
    runtime = model_dir / "aero_twin"
    runtime.mkdir(exist_ok=True)
    for name_file in ("__init__.py", "data.py", "physics.py", "advanced.py", "alarm.py", "pipeline.py"):
        shutil.copyfile(Path(__file__).with_name(name_file), runtime / name_file)
    requirements = ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl")
    (model_dir / "requirements.txt").write_text(
        "".join(f"{dep}=={importlib.metadata.version(dep)}\n" for dep in requirements), encoding="ascii")
    save(model_dir / "metadata.json", {"model": meta["family"], "candidate_id": name, "format": "AERO-TWIN V2",
        "features": ordered_names, "configuration": meta["features"], "units": {"RPM": "rpm", "FFlow": "US gal/h", "CHT": "deg F"},
        "sampling_hz": 1, "warmup_s": 30, "fill_limit_s": 5, "classes": CLASSES, "policy": choice["policy"],
        "thermal_coefficients": coefficients.tolist(), "quantization": [1, .01, .1, .1, .1, .1],
        "uncalibrated_probabilities": True, "python": platform.python_version(),
        "dependencies": {p: importlib.metadata.version(p) for p in prior["dependencies"]},
        "sha256": hashlib.sha256((model_dir/"aero_twin.joblib").read_bytes()).hexdigest()})
    return artifact


def run(v1, v2, stage):
    cache_dir = v2 / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    prior = load(v1 / "reports/metrics.json")
    table = pd.read_csv(v1 / "reports/split_manifest.csv")
    verify_manifest(table)
    coefficients = np.load(v1 / "cache/thermal.npy", allow_pickle=False)
    val, train = (matrix_cache(v1, s) for s in ("validation", "train"))
    fold = Fold(v1, table, val)
    v1_prob = v1_predictions(v1, V1_ID, "validation")
    diagnostic_path = v2 / "reports/development_diagnostics.json"
    if not diagnostic_path.exists():
        save(diagnostic_path, diagnostics(v1, prior, val, train, table, fold, coefficients, v1_prob))
    models = {v1_checkpoint(v1, r): {**r, "family": r["name"], "size_bytes": r["model_bytes"]} for r in prior["models"]}
    path_a = cache_dir / "stage_a.json"
    if not path_a.exists():
        rows = []
        for name in models:
            rows.extend(evaluate_policies(name, v1_predictions(v1, name, "validation"), fold))
        save(path_a, rows)
    rows = load(path_a)
    baseline = next(r for r in rows if r["id"] == V1_ID and r["policy"]["argmax"])
    first, _, _ = choose(rows, baseline)
    print(f"Stage A: {first['id']}, macro F1={first['macro_f1']:.4f}, false starts/h={first['false_alarms_per_normal_hour']:.2f}, event recall={first['event_recall']:.1%}", flush=True)
    if stage == "a":
        return
    xtrain = features_for(v1, v2, table, "train", train, coefficients, prior)
    xval = features_for(v1, v2, table, "validation", val, coefficients, prior)
    models.update(additional_fits(v1, v2, val, train, xtrain, xval, table, prior))
    for name in CANDIDATES:
        path = cache_dir / (name + "_policies.json")
        if not path.exists():
            save(path, evaluate_policies(name, np.load(cache_dir / (name+"_vprob.npy"), allow_pickle=False), fold))
        rows.extend(load(path))
    winner, frontier, constraints = choose(rows, baseline)
    best = {k: choose([r for r in rows if r["id"] == k] + [baseline], baseline)[0] for k in models}
    best = {name: value if value["id"] == name else max((r for r in rows if r["id"] == name and
             r["event_recall"] >= baseline["event_recall"]*.65), key=lambda r: r["macro_f1"], default=next(
             r for r in rows if r["id"] == name and r["policy"]["argmax"])) for name, value in best.items()}
    save(v2 / "reports/validation_selection.json", {"selected": winner, "constraints": constraints,
        "stage_a_best": first, "frontier": frontier, "candidates": best, "policy_grid": rows,
        "classifier_fits": sum(params[2] for params in CANDIDATES.values())})
    artifact = package(v1, v2, winner, models, coefficients, prior)
    print(f"Frozen validation winner: {winner['id']}; macro F1={winner['macro_f1']:.4f}; false starts/h={winner['false_alarms_per_normal_hour']:.2f}; event recall={winner['event_recall']:.1%}", flush=True)
    if stage == "develop":
        return
    from .final_evaluation import evaluate
    evaluate(v1, v2, val, xval, table, prior, models, winner, best, artifact, fold)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1", type=Path, default=Path("aero_twin/run"))
    parser.add_argument("--output", type=Path, default=Path("aero_twin/v2"))
    parser.add_argument("--stage", choices=("a", "develop", "all"), default="all")
    args = parser.parse_args()
    if args.v1.resolve() == args.output.resolve():
        parser.error("Use separate V1 and V2 directories")
    with threadpool_limits(limits=2):
        run(args.v1, args.output, args.stage)


if __name__ == "__main__":
    main()



