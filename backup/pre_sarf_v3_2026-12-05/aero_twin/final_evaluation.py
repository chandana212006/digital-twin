"""Evaluate frozen V2 candidates, verify inference and render delivery reports."""

from pathlib import Path
import time

import joblib
import numpy as np

from .advanced import public_probs
from .alarm import Policy, decide
from .data import SEED, SENSORS, read_flight
from .final_demo import replay
from .optimize import CANDIDATES, V1_ID, features_for, load, matrix_cache, save, v1_predictions
from .perturb import stress
from .selection import Fold
from .train import scores_for


def evaluate(v1, v2, val, xval, table, prior, models, winner, choices, artifact, val_fold):
    cache = v2 / "cache"
    reports = v2 / "reports"
    stress_path = reports / "validation_perturbations.json"
    if not stress_path.exists():
        original = joblib.load(v1 / "models/aero_twin.joblib")
        save(stress_path, stress(v1, table, val, {"v1": original, "final": artifact}, include_blocks=True))
    test = matrix_cache(v1, "test")
    test_fold = Fold(v1, table, test)
    x4 = features_for(v1, v2, table, "test", test, artifact["coefficients"], prior)
    previous_probability = v1_predictions(v1, V1_ID, "test")
    previous = previous_probability.argmax(axis=1).astype(np.uint8)
    reference = test_fold.score(previous, True)
    test_outputs = {}
    comparisons = []

    for name, choice in choices.items():
        model = models[name]
        path = cache / f"{name}_test_probability.npy"
        start = time.perf_counter()
        if path.exists():
            prob = np.load(path, allow_pickle=False)
            batch = load(path.with_suffix(".json"))["batch_us"]
        elif name in CANDIDATES:
            model_object, _ = joblib.load(cache / (name + ".joblib"))
            x = x4 if model["features"] == "F4" else test["x"]
            prob = public_probs(model_object, x).astype(np.float32)
            batch = (time.perf_counter()-start)*1e6/len(prob)
            np.save(path, prob)
            save(path.with_suffix(".json"), {"batch_us": batch})
        else:
            prob = v1_predictions(v1, name, "test")
            batch = model["batch_us_per_sample"]
            # These are V1 runtime measurements with the same estimator and feature inputs.
        pred = decide(prob, test_fold.starts, Policy(**choice["policy"]))
        test_outputs[name] = (prob, pred)
        comparisons.append({"id": name, "model": model["family"], "features": model["features"], "stage": "V2",
                            "policy": choice["policy"], "fit_s": model["train_s"], "batch_us": batch,
                            "size_bytes": model["size_bytes"], "validation": choice, "test": test_fold.score(pred, True)})
    final = next(row for row in comparisons if row["id"] == winner["id"])
    final_probability, final_prediction = test_outputs[winner["id"]]
    # The winner must be assessed with the exact frozen validation policy, including fallback cases.
    if final["policy"] != winner["policy"]:
        final_prediction = decide(final_probability, test_fold.starts, Policy(**winner["policy"]))
        final = {**final, "policy": winner["policy"], "validation": winner, "test": test_fold.score(final_prediction, True)}
    valid_outputs = np.load(cache / f"{winner['id']}_vprob.npy", allow_pickle=False) if winner["id"] in CANDIDATES else v1_predictions(v1, winner["id"], "validation")
    val_previous = v1_predictions(v1, V1_ID, "validation").argmax(axis=1).astype(np.uint8)
    val_prediction = decide(valid_outputs, val_fold.starts, Policy(**winner["policy"]))
    evidence = {"validation": val_fold.confidence(val_previous, val_prediction, SEED),
                "reused_test_exploratory": test_fold.confidence(previous, final_prediction, SEED)}
    np.savez(cache / "frozen_predictions.npz", previous=previous, final=final_prediction, probabilities=final_probability)

    for row in prior["models"]:
        name = Path(row["file"]).stem
        pred = v1_predictions(v1, name, "test").argmax(axis=1).astype(np.uint8)
        comparisons.append({"id": name, "model": row["name"], "features": row["features"], "stage": "V1",
                            "fit_s": row["train_s"], "batch_us": row["batch_us_per_sample"], "size_bytes": row["model_bytes"],
                            "validation": {"macro_f1": row["validation"]["macro_f1"]}, "test": test_fold.score(pred, True)})
    scores = scores_for(test, prior["thermal"])
    for label in ("CUSUM", "Threshold"):
        row = prior["baseline_comparison"][label]
        alarms = scores[label, row["k"]] > row["h"]
        result = test_fold.score(alarms.astype(np.uint8), True)
        result.update({"macro_f1": None, "accuracy": None, "balanced_accuracy": None, "confusion": None,
                       "thermal_rise_recall": None, "thermal_drop_recall": None, "recall": None, "throttle_recall": None})
        comparisons.append({"id": label, "model": label, "features": "RPM/fuel rate + 1s thermal residuals",
                            "stage": "V1 baseline", "fit_s": None, "batch_us": None, "size_bytes": None,
                            "validation": {"binary": {"f1": row["validation_binary_f1"]}}, "test": result})

    source = v1.parent.parent / "CAFUC2"
    specimen = load(v1 / "reports/representative_flight.json")
    path = source / specimen["path"]
    if not path.is_file():
        raise FileNotFoundError(f"Verified replay requires {path}")
    expected = test["flight"] == specimen["variant_id"]
    replayed, records = replay(v2 / "models/final", path, expected=(
        final_probability[expected], final_prediction[expected]))
    replayed["flight"] = path.as_posix()
    model_path = v2 / "models/final/aero_twin.joblib"
    result = {"selected": {**final, "final_artifact_bytes": model_path.stat().st_size}, "original_selected": reference,
              "validation_original": val_fold.score(val_previous, True), "comparisons": comparisons,
              "paired_flight_bootstrap_95": evidence, "replay": replayed, "perturbations": load(stress_path),
              "selection_constraints": load(reports/"validation_selection.json")["constraints"],
              "source_groups": {"validation": len(val_fold.groups), "reused_test": len(test_fold.groups)},
              "test_eligible_rows": len(test_fold.y), "test_scope": "Exploratory reuse of the previously viewed V1 test set.",
              "training_fit_count": sum(v[2] for v in CANDIDATES.values()),
              "v1_reference": str(v1), "xgboost": "Not evaluated. XGBoost was absent and pip could not resolve a compatible distribution from the official index.",
              "thermal_v1": prior["thermal"]["thermal_test"],
              "final_model_input_names": artifact["feature_names"]}
    save(reports / "metrics.json", result)
    from .final_report import generate
    generate(v1, v2, result, specimen, read_flight(path), records, previous[expected])
    print(f"Exploratory test: macro F1={final['test']['macro_f1']:.4f}, binary F1={final['test']['binary']['f1']:.4f}, "
          f"false starts/h={final['test']['false_alarms_per_normal_hour']:.2f}, events={final['test']['event_recall']:.1%}; "
          f"replay {replayed['end_to_end_ms_per_sample']:.2f}ms/sample", flush=True)

