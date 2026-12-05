"""Run the predefined 3 x 3 experiment and cache features and predictions."""

import argparse
import importlib.metadata
import json
import platform
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import CLASSES, SEED, describe, load_flight, prepare, verify_manifest
from .evaluation import binary, bootstrap, classify, cusum, operational, signals
from .physics import HORIZONS, RAW, TEMPORAL, eligible, feature_names, features, filled, fit_thermal

WIDTHS = {"F1": RAW, "F2": TEMPORAL, "F3": len(feature_names())}
MODELS = ("Logistic Regression", "Random Forest", "Histogram Gradient Boosting")
THREADS = 2


def build_cache(table, output, smoke):
    train = table[table.split == "train"]
    normals = train[train.kind == 0].sort_values("group")
    groups = normals.group.to_numpy()

    def fit(ids):
        return fit_thermal(load_flight(output, i)[0] for i in ids)

    coefficients, diagnostics = fit(normals.id)
    fold_models = {}
    folds = {}
    for fold, (fit_index, predict_index) in enumerate(KFold(4, shuffle=True, random_state=SEED).split(groups)):
        model, _ = fit(normals.id.to_numpy()[fit_index])
        train_groups = set(groups[fit_index])
        for group in groups[predict_index]:
            if group in train_groups:
                raise ValueError("OOF leakage")
            fold_models[group] = model
            folds[group] = fold
    np.save(output / "cache/thermal.npy", coefficients)
    thermal_data = {"coefficients_a_b_c_d": coefficients.tolist(), "diagnostics": diagnostics,
                    "training_residual_folds": folds, "thermal_test": {}}
    normal_stats = []
    eval_acc = {}
    split_counts = {}
    rng = np.random.default_rng(SEED)
    for split, subset in table.groupby("split", sort=False):
        combined = {name: [] for name in ("x", "y", "flight", "row")}
        eligible_counts = np.zeros(3, dtype=np.int64)
        raw_counts = np.zeros(3, dtype=np.int64)
        normal_fraction = min(1., (3500 if smoke else 65000) / subset.rows.sum())
        for record in subset.itertuples():
            raw, truth = load_flight(output, record.id)
            thermal = fold_models[record.group] if split == "train" else coefficients
            matrix, predictions, _ = features(raw, thermal)
            if matrix.shape[1] != WIDTHS["F3"]:
                raise RuntimeError("Feature schema mismatch")
            keep = eligible(matrix)
            idx = np.flatnonzero(keep)
            raw_counts += np.bincount(truth, minlength=3)
            eligible_counts += np.bincount(truth[idx], minlength=3)
            if split == "train":
                if record.kind == 0:
                    normal_stats.append(signals(matrix[idx]))
                anomalies = idx[truth[idx] > 0]
                normal = idx[truth[idx] == 0]
                normal = rng.choice(normal, size=round(len(normal) * normal_fraction), replace=False)
                if smoke and len(anomalies) > 100:
                    anomalies = rng.choice(anomalies, 100, replace=False)
                idx = np.sort(np.r_[normal, anomalies])
            elif split == "test" and record.kind == 0:
                x = filled(raw)
                for h, pred in predictions.items():
                    prev = np.full_like(pred, np.nan)
                    prev[h:] = x[:-h, 2:]
                    for col in range(4):
                        t = x[:, col + 2]
                        valid = np.isfinite(t) & np.isfinite(pred[:, col]) & np.isfinite(raw[:, col+2])
                        truth_temp = t[valid]
                        for name, forecast in (("grey_box", pred), ("persistence", prev)):
                            err = truth_temp - forecast[valid, col]
                            stats = eval_acc.setdefault((h, col, name), np.zeros(6))
                            stats += [len(err), np.abs(err).sum(), err @ err, truth_temp.sum(),
                                      truth_temp @ truth_temp, np.abs(forecast[valid, col]).sum()]
            combined["x"].append(matrix[idx])
            combined["y"].append(truth[idx])
            combined["flight"].append(np.full(len(idx), record.id, dtype=np.int32))
            combined["row"].append(idx.astype(np.int32))
        dataset = {name: np.concatenate(items) for name, items in combined.items()}
        if set(dataset["y"]) != {0, 1, 2}:
            raise ValueError(f"Missing class in {split}")
        np.savez(output / "cache" / f"{split}.npz", **dataset)
        split_counts[split] = {"raw": raw_counts.tolist(), "eligible": eligible_counts.tolist(),
                               "used": np.bincount(dataset["y"], minlength=3).tolist()}
        print(f"{split}: {split_counts[split]}", flush=True)
    for (h, col, name), (n, sae, sse, sy, syy, _) in eval_acc.items():
        thermal_data["thermal_test"].setdefault(str(h), {}).setdefault(str(col + 1), {})[name] = {
            "n": int(n), "mae": float(sae/n), "rmse": float(np.sqrt(sse/n)), "r2": float(1-sse/(syy-sy*sy/n))}
    train_z = np.concatenate(normal_stats)
    thermal_data["baseline_reference"] = {"mean": train_z.mean(axis=0, dtype=float).tolist(),
                                          "sd": np.maximum(train_z.std(axis=0, dtype=float), .01).tolist()}
    thermal_data["split_counts"] = split_counts
    (output / "cache/thermal.json").write_text(json.dumps(thermal_data, indent=2), encoding="utf-8")


def make_classifier(name, smoke):
    if name == MODELS[0]:
        return make_pipeline(StandardScaler(), LogisticRegression(
            class_weight="balanced", C=1., max_iter=200 if smoke else 1400, tol=1e-4, random_state=SEED))
    if name == MODELS[1]:
        return RandomForestClassifier(n_estimators=5 if smoke else 64, max_depth=14, min_samples_leaf=5,
                                      max_samples=.7, n_jobs=THREADS, class_weight="balanced", random_state=SEED)
    return HistGradientBoostingClassifier(max_iter=5 if smoke else 100, max_leaf_nodes=23, min_samples_leaf=25,
                                          l2_regularization=1., early_stopping=False, class_weight="balanced",
                                          random_state=SEED)


def scores_for(data, thermal_data):
    ref = thermal_data["baseline_reference"]
    z = (signals(data["x"]) - ref["mean"]) / ref["sd"]
    rate = np.abs(z).max(axis=1)
    result = {("Threshold", 0): rate}
    for k in (.5, 1, 2):
        response = np.empty(len(z))
        starts = np.flatnonzero(np.r_[True, np.diff(data["flight"]) != 0, True])
        for start, end in zip(starts[:-1], starts[1:]):
            row = data["row"][start:end]
            full = np.full((row[-1] + 1, z.shape[1]), np.nan)
            full[row] = np.clip(z[start:end], -8, 8)
            response[start:end] = cusum(full, k)[row]
        result["CUSUM", k] = response
    return result


def run(output, smoke):
    table = pd.read_csv(output / "reports/split_manifest.csv")
    verify_manifest(table)
    if not (output / "cache/thermal.json").exists():
        build_cache(table, output, smoke)
    thermal = json.loads((output / "cache/thermal.json").read_text(encoding="utf-8"))
    train, validation, test = [dict(np.load(output / "cache" / f"{s}.npz", allow_pickle=False))
                               for s in ("train", "validation", "test")]
    modeldir = output / "models"
    modeldir.mkdir(exist_ok=True)
    rows = []
    predictions = {}
    for name in MODELS:
        for config, width in WIDTHS.items():
            filename = f"{name.lower().replace(' ', '_')}_{config}"
            path = modeldir / f"{filename}.joblib"
            cache = output / "cache" / f"{filename}_predictions.npz"
            if path.exists() and cache.exists():
                with np.load(cache, allow_pickle=False) as data:
                    p_val, p_test = data["p_val"], data["p_test"]
                    elapsed, latency, converged = float(data["elapsed"]), float(data["latency"]), bool(data["converged"])
            else:
                model = make_classifier(name, smoke)
                start = time.perf_counter()
                with warnings.catch_warnings(record=True) as recorded:
                    warnings.simplefilter("always", ConvergenceWarning)
                    model.fit(train["x"][:, :width], train["y"])
                elapsed = time.perf_counter() - start
                converged = not any(issubclass(w.category, ConvergenceWarning) for w in recorded)
                p_val = model.predict_proba(validation["x"][:, :width]).astype(np.float32)
                start = time.perf_counter()
                p_test = model.predict_proba(test["x"][:, :width]).astype(np.float32)
                latency = (time.perf_counter() - start) * 1e6 / len(p_test)
                joblib.dump(model, path, compress=3)
                np.savez(cache, p_val=p_val, p_test=p_test, elapsed=elapsed, latency=latency, converged=converged)
            val_metrics = classify(validation["y"], p_val)
            rows.append({"name": name, "features": config, "width": width, "validation": val_metrics,
                         "train_s": elapsed, "batch_us_per_sample": latency, "converged": converged,
                         "model_bytes": path.stat().st_size, "file": path.name})
            predictions[name, config] = p_test
            print(f"{name:28} {config} val F1={val_metrics['macro_f1']:.4f} train={elapsed:.2f}s", flush=True)

    selected = max(rows, key=lambda r: (r["validation"]["macro_f1"],
                                       min(r["validation"]["classes"][c]["f1"] for c in CLASSES[1:]), -r["train_s"]))
    validation_scores = scores_for(validation, thermal)
    selected_thresholds = {}
    for name, grid in (("Threshold", (2, 3, 4, 6, 8, 12, 20)), ("CUSUM", (5, 10, 20, 50))):
        candidates = [(binary(validation["y"], score > h)["f1"], -h, -k)
                      for (method, k), score in validation_scores.items() if method == name for h in grid]
        f1, neg_h, neg_k = max(candidates)
        selected_thresholds[name] = {"k": -neg_k, "h": -neg_h, "validation_binary_f1": f1}
    test_table = table[table.split == "test"]
    test_scores = scores_for(test, thermal)
    baselines = {}
    for name, setting in selected_thresholds.items():
        score = test_scores[name, setting["k"]]
        baselines[name] = {**setting, **operational(output, test_table, test["flight"], test["row"],
                                                   test["y"], score > setting["h"])}
    selected_key = selected["name"], selected["features"]
    winner = predictions[selected_key].argmax(axis=1)
    baselines["Selected ML"] = operational(output, test_table, test["flight"], test["row"], test["y"], winner != 0)
    ci, effects = bootstrap(test["y"], test["flight"], table.set_index("id").group.to_dict(), predictions,
                            SEED, repeats=200 if smoke else 1000)
    for row in rows:
        key = row["name"], row["features"]
        row["test"] = classify(test["y"], predictions[key])
        row["test"]["macro_f1_ci95"] = ci[key]
    artifact = {"classifier": joblib.load(modeldir / selected["file"]),
                "coefficients": np.load(output / "cache/thermal.npy", allow_pickle=False),
                "width": selected["width"], "classes": CLASSES, "configuration": selected["features"],
                "feature_names": feature_names()[:selected["width"]]}
    joblib.dump(artifact, modeldir / "aero_twin.joblib", compress=3)
    report = {"seed": SEED, "threads": THREADS, "python": platform.python_version(),
              "dependencies": {pkg: importlib.metadata.version(pkg) for pkg in
                               ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "matplotlib", "threadpoolctl")},
              "smoke": smoke, "selected": selected, "models": rows, "baseline_comparison": baselines,
              "f3_minus_f2_ci95": effects, "thermal": thermal}
    (output / "reports/metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    np.savez(output / "cache/selected_scores.npz", prediction=winner, cusum=test_scores["CUSUM", baselines["CUSUM"]["k"]])
    from .report import generate
    generate(output, report, table)
    print(f"Selected {selected_key}; test F1={selected['test']['macro_f1']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("CAFUC2"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.output is None:
        args.output = Path("aero_twin/smoke" if args.smoke else "aero_twin/run")
    prior_metrics = args.output / "reports/metrics.json"
    if prior_metrics.exists() and json.loads(prior_metrics.read_text(encoding="utf-8"))["smoke"] != args.smoke:
        parser.error("Choose a separate output directory for smoke and main runs")
    with threadpool_limits(limits=THREADS):
        if not (args.output / "reports/split_manifest.csv").exists():
            prepare(args.data.resolve(), args.output, args.smoke)
        run(args.output, args.smoke)


if __name__ == "__main__":
    main()

