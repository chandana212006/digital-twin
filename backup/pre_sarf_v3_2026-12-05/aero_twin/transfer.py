"""Exploratory unseen-aircraft-type transfer with the architecture fixed."""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from .data import SEED, load_flight
from .evaluation import classify
from .physics import eligible, features, fit_thermal
from .train import make_classifier


def fit_fold(output, train, heldout, selected):
    normals = train[train.kind == 0].sort_values("group")

    def thermal_fit(ids):
        return fit_thermal(load_flight(output, flight_id)[0] for flight_id in ids)[0]

    model = thermal_fit(normals.id)
    group_models = {}
    for train_idx, predict_idx in KFold(4, shuffle=True, random_state=SEED).split(normals):
        fold = thermal_fit(normals.iloc[train_idx].id)
        group_models.update({group: fold for group in normals.iloc[predict_idx].group})
    random = np.random.default_rng(SEED)
    x_blocks, y_blocks = [], []
    normal_fraction = min(1., 65000 / train.rows.sum())
    width = selected["width"]
    for row in train.itertuples():
        raw, truth = load_flight(output, row.id)
        matrix, _, _ = features(raw, group_models[row.group])
        keep = eligible(matrix)
        pos = np.flatnonzero(keep & (truth > 0))
        neg = np.flatnonzero(keep & (truth == 0))
        idx = np.sort(np.r_[pos, random.choice(neg, round(normal_fraction * len(neg)), replace=False)])
        x_blocks.append(matrix[idx, :width])
        y_blocks.append(truth[idx])
    classifier = make_classifier(selected["name"], smoke=False)
    start = time.perf_counter()
    classifier.fit(np.concatenate(x_blocks), np.concatenate(y_blocks))
    fit_seconds = time.perf_counter() - start
    probs, labels, sample_counts = [], [], []
    for row in heldout.itertuples():
        raw, truth = load_flight(output, row.id)
        matrix, _, _ = features(raw, model)
        keep = eligible(matrix)
        probs.append(classifier.predict_proba(matrix[keep, :width]))
        labels.append(truth[keep])
        sample_counts.append(int(keep.sum()))
    return {"metrics": classify(np.concatenate(labels), np.concatenate(probs)),
            "train_groups": train.group.nunique(), "test_groups": heldout.group.nunique(),
            "fit_seconds": fit_seconds, "eligible_rows": sum(sample_counts)}, classifier, model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("aero_twin/run"))
    args = parser.parse_args()
    out = args.output
    reports = out / "reports"
    table = pd.read_csv(reports / "split_manifest.csv")
    table["type"] = table.group.str.split("/").str[0]
    selected = json.loads((reports / "metrics.json").read_text(encoding="utf-8"))["selected"]
    target = out / "models/aircraft_transfer"
    target.mkdir(exist_ok=True)
    results = {}
    with threadpool_limits(limits=2):
        for aircraft in sorted(table.type.unique()):
            train = table[(table.split == "train") & (table.type != aircraft)]
            test = table[(table.split == "test") & (table.type == aircraft)]
            checkpoint = target / f"{aircraft}.json"
            if checkpoint.exists():
                results[aircraft] = json.loads(checkpoint.read_text(encoding="utf-8"))
            else:
                row, classifier, thermal = fit_fold(out, train, test, selected)
                joblib.dump({"classifier": classifier, "coefficients": thermal}, target / f"{aircraft}.joblib", compress=3)
                checkpoint.write_text(json.dumps(row, indent=2), encoding="utf-8")
                results[aircraft] = row
            print(f"{aircraft}: transfer macro F1 {results[aircraft]['metrics']['macro_f1']:.4f}", flush=True)
    (reports / "aircraft_transfer.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    lines = ["# Aircraft-held-out transfer", "",
             f"Fixed architecture · {selected['name']} / {selected['features']}. Each fold refits all coefficients and "
             "the classifier using only the original training groups from the other three types. It scores the "
             "original test flights of the excluded type. Architecture selection used all four types in the separate "
             "main validation set, so type transfer is exploratory and the test flights remain untouched.", "",
             "| Excluded aircraft type | Train / test groups | Scored rows | Macro F1 | Fit (s) |",
             "|---|---:|---:|---:|---:|"]
    for aircraft, row in results.items():
        lines.append(f"| {aircraft} | {row['train_groups']} / {row['test_groups']} | {row['eligible_rows']:,} | "
                     f"{row['metrics']['macro_f1']:.4f} | {row['fit_seconds']:.2f} |")
    (reports / "aircraft_transfer.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
