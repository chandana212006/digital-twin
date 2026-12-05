"""Physically motivated features layered on the existing F3 ordering."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .data import SENSORS
from .physics import change, eligible, feature_names, features, filled

F3 = len(feature_names())
SIGNED_1 = slice(49, 53)
SIGNED_5 = slice(69, 73)
SIGNED_30 = slice(77, 81)
EXTRA_NAMES = [
    *(f"median residual 5s {sensor}" for sensor in SENSORS[2:]),
    *(f"signed accumulation residual 12s {sensor}" for sensor in SENSORS[2:]),
    *(f"cross-cylinder contrast residual 5s {sensor}" for sensor in SENSORS[2:]),
    *(f"cross-cylinder contrast residual 30s {sensor}" for sensor in SENSORS[2:]),
    *(f"minimum signed residual {h}s" for h in (1, 5, 30)),
    *(f"maximum signed residual {h}s" for h in (1, 5, 30)),
    "normalized RPM-fuel rate mismatch 1s", "normalized RPM-fuel rate mismatch 5s",
]


def extended_names():
    return feature_names() + EXTRA_NAMES


def extend(matrix, telemetry):
    """Use trailing windows shorter than F3's existing 30 s warm-up."""
    residual = matrix[:, SIGNED_1]
    med = np.full_like(residual, np.nan)
    integral = np.full_like(residual, np.nan)
    if len(matrix) >= 5:
        med[4:] = np.median(sliding_window_view(residual, 5, axis=0), axis=-1)
    if len(matrix) >= 12:
        integral[11:] = sliding_window_view(residual, 12, axis=0).sum(axis=-1)
    signed = [residual, matrix[:, SIGNED_5], matrix[:, SIGNED_30]]
    coupling = matrix[:, 6] / 3000 - matrix[:, 7] / 20
    delta = change(telemetry[:, :2], 5)
    return np.column_stack([matrix, med, integral,
                            *(e - np.median(e, axis=1, keepdims=True) for e in signed[1:]),
                            *(e.min(axis=1) for e in signed),
                            *(e.max(axis=1) for e in signed),
                            coupling, delta[:, 0]/3000 - delta[:, 1]/20]).astype(np.float32)


def extract(raw, coefficients, extended):
    matrix, forecasts, residual = features(raw, coefficients)
    if extended:
        matrix = extend(matrix, filled(raw))
    return matrix, forecasts, residual


def on_v1_population(matrix):
    """Neutralize unavailable added features without discarding V1-eligible rows."""
    result = matrix.copy()
    extras = result[:, F3:]
    extras[~np.isfinite(extras)] = 0
    return result


def internal_probs(classifier, matrix):
    if isinstance(classifier, tuple):
        gate, types = classifier
        anomaly = gate.predict_proba(matrix)[:, 1]
        prob = types.predict_proba(matrix) * anomaly[:, None]
        return np.column_stack((1-anomaly, prob))
    return classifier.predict_proba(matrix)


def public_probs(classifier, matrix):
    probs = internal_probs(classifier, matrix)
    if probs.shape[1] == 4:
        return np.column_stack((probs[:, :2], probs[:, 2:].sum(axis=1)))
    return probs


class ThermalDropBlend:
    """Give high-confidence evidence from a fall-only detector a bounded vote."""

    def __init__(self, base, specialist):
        self.base = base
        self.specialist = specialist

    def predict_proba(self, matrix):
        original = self.base.predict_proba(matrix[:, :F3])
        fall = self.specialist.predict_proba(matrix)[:, 1] ** 3
        probability = original * (1-fall[:, None])
        probability[:, 2] += fall
        return probability
