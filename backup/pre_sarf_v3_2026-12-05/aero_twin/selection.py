"""Fast flight-aligned operational metrics for threshold selection."""

import numpy as np

from .data import CLASSES, intervals, load_labels
from .evaluation import binary, confusion, macro, ratio


class Fold:
    def __init__(self, archive, table, data):
        self.y = data["y"]
        self.flight = data["flight"]
        self.row = data["row"]
        self.starts = np.r_[True, (np.diff(self.flight) != 0) | (np.diff(self.row) != 1)]
        self.normal = self.y == 0
        self.normal_hours = self.normal.sum() / 3600
        kinds = table.set_index("id").family.to_dict()
        self.rise = (self.y == 2) & np.isin(self.flight, [i for i, k in kinds.items() if k == "thermal_rise"])
        self.drop = (self.y == 2) & ~self.rise
        original = table.set_index("id").group.to_dict()
        groups = sorted({original[i] for i in np.unique(self.flight)})
        lookup = {g: i for i, g in enumerate(groups)}
        self.groups = groups
        self.group = np.array([lookup.get(original.get(i), -1) for i in range(self.flight.max()+1)])[self.flight]
        self.event = np.zeros(len(self.y), dtype=np.int32)
        self.event_offset = np.zeros_like(self.event)
        self.event_group = [-1]
        self.event_family = [""]
        identifier = 0
        boundaries = np.flatnonzero(np.r_[True, np.diff(self.flight) != 0, True])
        for start, stop in zip(boundaries[:-1], boundaries[1:]):
            flight_id = self.flight[start]
            truth = load_labels(archive, flight_id)
            for begin, end in intervals(truth > 0):
                identifier += 1
                self.event_group.append(lookup[original[flight_id]])
                self.event_family.append(kinds[flight_id])
                indices = self.row[start:stop].searchsorted([begin, end]) + start
                rows = slice(*indices)
                self.event[rows] = identifier
                self.event_offset[rows] = self.row[rows] - begin
        self.event_group = np.array(self.event_group)
        self.event_family = np.array(self.event_family)
        self.events = identifier
        self.positive = np.flatnonzero(self.event > 0)

    def components(self, pred):
        alarm = pred > 0
        alarm_starts = alarm & (self.starts | ~np.r_[False, alarm[:-1]])
        false = alarm_starts & self.normal
        positive = self.positive[alarm[self.positive]]
        delay = np.full(self.events+1, np.iinfo(np.int32).max, dtype=np.int32)
        np.minimum.at(delay, self.event[positive], self.event_offset[positive])
        detected = delay != np.iinfo(np.int32).max
        return alarm, false, detected, delay

    def score(self, pred, detailed=False):
        cm = confusion(self.y, pred)
        recall = ratio(np.diag(cm), cm.sum(axis=1))
        alarm, false, detected, delay = self.components(pred)
        result = {"macro_f1": float(macro(cm)), "accuracy": float(np.trace(cm)/len(self.y)),
                  "balanced_accuracy": float(recall.mean()), "confusion": cm.tolist(),
                  "precision": ratio(np.diag(cm), cm.sum(axis=0)).tolist(), "recall": recall.tolist(),
                  "thermal_rise_recall": float((pred[self.rise] == 2).mean()),
                  "thermal_drop_recall": float((pred[self.drop] == 2).mean()),
                  "throttle_recall": float(recall[1]),
                  "binary": binary(self.y, alarm),
                  "false_alarms_per_normal_hour": float(false.sum() / self.normal_hours),
                  "normal_alarm_fraction": float(alarm[self.normal].mean()),
                  "event_recall": float(detected.sum()/self.events)}
        if detailed:
            result.update({"normal_hours": float(self.normal_hours), "false_starts": int(false.sum()),
                           "detected_events": int(detected.sum()), "total_events": self.events,
                           "delay_median_s": float(np.median(delay[detected])) if detected.any() else None,
                           "delay_p90_s": float(np.percentile(delay[detected], 90)) if detected.any() else None,
                           "event_families": {str(f): {"events": int((self.event_family == f).sum()),
                                                      "detected": int(detected[self.event_family == f].sum())}
                                              for f in sorted(set(self.event_family) - {""})}})
        return result

    def confidence(self, previous, final, seed, n=1000):
        count = len(self.groups)
        w = np.random.default_rng(seed).multinomial(count, np.full(count, 1/count), size=n)
        normals = w @ np.bincount(self.group[self.normal], minlength=count)
        totals = w @ np.bincount(self.event_group[1:], minlength=count)
        values = {}
        for key, pred in (("v1", previous), ("final", final)):
            cm = np.bincount(self.group * 9 + self.y * 3 + pred, minlength=count*9).reshape(count, 9)
            matrices = (w @ cm).reshape(-1, 3, 3)
            alarm, false, detected, _ = self.components(pred)
            tp = matrices[:, 1:, 1:].sum(axis=(1,2))
            fp = matrices[:, 0, 1:].sum(axis=1)
            fn = matrices[:, 1:, 0].sum(axis=1)
            values[key] = {"macro_f1": macro(matrices), "binary_f1": ratio(2*tp, 2*tp + fp + fn),
                           "false_alarms_per_normal_hour": (w @ np.bincount(self.group[false], minlength=count)) * 3600 / normals,
                           "event_recall": (w @ np.bincount(self.event_group[detected], minlength=count)) / totals,
                           "normal_alarm_fraction": (w @ np.bincount(self.group[alarm & self.normal], minlength=count)) / normals}
        out = {}
        for metric in values["final"]:
            out[metric] = {"v1": np.percentile(values["v1"][metric], [2.5,97.5]).tolist(),
                           "final": np.percentile(values["final"][metric], [2.5,97.5]).tolist(),
                           "delta": np.percentile(values["final"][metric]-values["v1"][metric], [2.5,97.5]).tolist()}
        return out
