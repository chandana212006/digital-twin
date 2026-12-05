"""Binary detection scores, event metrics and grouped confidence intervals."""

import numpy as np
from sklearn.metrics import average_precision_score

from .data import CLASSES, intervals


def confusion(y, pred):
    return np.bincount(y.astype(np.int64) * 3 + pred, minlength=9).reshape(3, 3)


def ratio(num, den):
    return np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den != 0)


def macro(cm):
    return ratio(2 * np.diagonal(cm, axis1=-2, axis2=-1), cm.sum(axis=-2) + cm.sum(axis=-1)).mean(axis=-1)


def classify(y, p):
    cm = confusion(y, p.argmax(axis=1))
    tp = np.diag(cm)
    recall = ratio(tp, cm.sum(axis=1))
    return {"accuracy": float(tp.sum() / cm.sum()), "macro_f1": float(macro(cm)),
            "balanced_accuracy": float(recall.mean()), "confusion": cm.tolist(),
            "classes": {name: {"precision": float(ratio(tp, cm.sum(axis=0))[i]), "recall": float(recall[i]),
                               "f1": float(ratio(2 * tp, cm.sum(axis=0) + cm.sum(axis=1))[i]),
                               "average_precision": float(average_precision_score(y == i, p[:, i])),
                               "support": int(cm.sum(axis=1)[i])} for i, name in enumerate(CLASSES)}}


def signals(matrix):
    return np.column_stack((matrix[:, 6:8], matrix[:, 49:53]))


def cusum(z, k):
    """Reflected sums, reset at flight boundaries and across unscorable gaps."""
    scores = np.full(len(z), np.nan)
    for start, end in intervals(np.isfinite(z).all(axis=1)):
        block = z[start:end]
        walks = np.cumsum(np.column_stack((block - k, -block - k)), axis=0)
        floor = np.minimum.accumulate(np.minimum(walks, 0), axis=0)
        scores[start:end] = (walks - floor).max(axis=1)
    return scores


def binary(y, alarms):
    positive = y > 0
    tp = int((positive & alarms).sum())
    fp = int((~positive & alarms).sum())
    fn = int((positive & ~alarms).sum())
    return {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "f1": 2 * tp / max(2 * tp + fp + fn, 1)}


def bootstrap(y, flight, group_by_id, predictions, seed, repeats=1000):
    groups = sorted({group_by_id[i] for i in np.unique(flight)})
    g_index = {g: i for i, g in enumerate(groups)}
    index = np.array([g_index[group_by_id[i]] if i in group_by_id and group_by_id[i] in g_index else -1
                      for i in range(flight.max() + 1)])[flight]
    weights = np.random.default_rng(seed).multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=repeats)
    scores = {}
    samples = {}
    for key, p in predictions.items():
        matrices = np.bincount(index * 9 + y.astype(int) * 3 + p.argmax(axis=1),
                               minlength=len(groups) * 9).reshape(len(groups), 9)
        samples[key] = macro((weights @ matrices).reshape(-1, 3, 3))
        scores[key] = np.percentile(samples[key], [2.5, 97.5]).tolist()
    effects = {}
    for model, cfg in predictions:
        if cfg == "F3":
            diff = samples[model, "F3"] - samples[model, "F2"]
            effects[model] = np.percentile(diff, [2.5, 97.5]).tolist()
    return scores, effects


def operational(output, table, flight_ids, rows, y, alarms):
    from .data import load_labels

    metric = binary(y, alarms)
    delays = []
    missed = 0
    false_events = 0
    event_counts = {CLASSES[1]: [0, 0], CLASSES[2]: [0, 0]}
    for record in table.itertuples():
        truth = load_labels(output, record.id)
        mask = flight_ids == record.id
        full = np.zeros(len(truth), dtype=bool)
        full[rows[mask]] = alarms[mask]
        alarm_starts = intervals(full)[:, 0]
        false_events += int((truth[alarm_starts] == 0).sum())
        for start, end in intervals(truth > 0):
            event_counts[CLASSES[int(truth[start])]][0] += 1
            detected = np.flatnonzero(full[start:end])
            if len(detected):
                delays.append(int(detected[0]))
                event_counts[CLASSES[int(truth[start])]][1] += 1
            else:
                missed += 1
    normal_hours = float((y == 0).sum() / 3600)
    return {**metric, "normal_hours": normal_hours, "false_alarm_events": false_events,
            "false_alarms_per_normal_hour": false_events / normal_hours,
            "event_detection_rate": len(delays) / max(len(delays) + missed, 1),
            "detected_events": len(delays), "missed_events": missed,
            "median_delay_s": float(np.median(delays)) if delays else None,
            "p90_delay_s": float(np.percentile(delays, 90)) if delays else None, "events_by_class": event_counts}

