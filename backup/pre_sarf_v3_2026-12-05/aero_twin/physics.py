"""Causal grey-box thermal forecasts and nested classifier features."""

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from numpy.lib.stride_tricks import sliding_window_view

from .data import SENSORS, quantize

HORIZONS = (1, 5, 30)
WINDOWS = (5, 30)
FILL_LIMIT = 5
WARMUP = 30
BUFFER = WARMUP + FILL_LIMIT + 1
RAW = len(SENSORS)
TEMPORAL = RAW * 8 + 1


def filled(x):
    return pd.DataFrame(quantize(x)).ffill(limit=FILL_LIMIT).to_numpy()


def fit_thermal(flights):
    # Accumulate four small least-squares systems with fixed engineering scaling.
    grams = np.zeros((4, 4, 4))
    rhs = np.zeros((4, 4))
    counts = np.zeros(4, dtype=int)
    for x in flights:
        x = filled(x)
        for cylinder in range(4):
            t = x[:, cylinder + 2]
            design = np.column_stack((x[:-1, 1] / 20, x[:-1, 0] / 3000,
                                      -t[:-1] / 400, np.ones(len(x) - 1)))
            target = np.diff(t)
            keep = np.isfinite(target) & np.isfinite(design).all(axis=1)
            mat = design[keep]
            grams[cylinder] += mat.T @ mat
            rhs[cylinder] += mat.T @ target[keep]
            counts[cylinder] += keep.sum()
    coefficients = []
    diagnostics = []
    for gram, cross, count in zip(grams, rhs, counts, strict=True):
        if count < 10 or np.linalg.matrix_rank(gram) != 4:
            raise ValueError("Insufficient normal training data for a cylinder model")
        upper = np.linalg.cholesky(gram).T
        result = lsq_linear(upper, np.linalg.solve(upper.T, cross),
                            bounds=([-np.inf, -np.inf, .00001 * 400, -np.inf],
                                    [np.inf, np.inf, .99 * 400, np.inf]))
        if not result.success:
            raise RuntimeError(result.message)
        coef = result.x / [20, 3000, 400, 1]
        coefficients.append(coef)
        cov = gram[:2, :2] / count - np.outer(gram[:2, 3], gram[:2, 3]) / count**2
        diagnostics.append({"transitions": int(count), "condition_number_scaled_design": float(np.linalg.cond(upper)),
                            "fuel_rpm_correlation": float(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])),
                            "discrete_pole": float(1 - coef[2])})
    return np.array(coefficients), diagnostics


def forecasts(x, coefficients, horizon):
    """Open-loop over horizon steps using only controls observed before target time."""
    result = np.full_like(x[:, 2:], np.nan, dtype=float)
    if len(x) <= horizon:
        return result
    a, b, c, d = coefficients.T
    pole = 1 - c
    forcing = x[:, 1, None] * a + x[:, 0, None] * b + d
    roll = x[:-horizon, 2:] * pole**horizon
    for lag in range(1, horizon + 1):
        roll += forcing[horizon - lag:len(x) - lag] * pole**(lag - 1)
    result[horizon:] = roll
    return result


def change(x, lag):
    result = np.full_like(x, np.nan)
    result[lag:] = x[lag:] - x[:-lag]
    return result


def rolling(x, width):
    mean = np.full_like(x, np.nan)
    deviation = np.full_like(x, np.nan)
    if len(x) >= width:
        windows = sliding_window_view(x, width, axis=0)
        mean[width - 1:] = windows.mean(axis=-1)
        deviation[width - 1:] = windows.std(axis=-1)
    return mean, deviation


def features(raw, coefficients):
    x = filled(raw)
    delta = change(x, 1)
    blocks = [x, delta]
    for width in WINDOWS:
        blocks.extend([*rolling(x, width), change(x, width)])
    temp = x[:, 2:]
    blocks.append((temp.max(axis=1) - temp.min(axis=1))[:, None])
    predictions = {h: forecasts(x, coefficients, h) for h in HORIZONS}
    residual = temp - predictions[1]
    blocks.extend([residual, np.abs(residual), *rolling(residual, 5), change(residual, 5)])
    for h in HORIZONS[1:]:
        error = temp - predictions[h]
        blocks.extend([error, np.abs(error)])
    matrix = np.column_stack(blocks).astype(np.float32)
    return matrix, predictions, residual


def eligible(matrix):
    return np.isfinite(matrix).all(axis=1)


def feature_names():
    names = SENSORS + [f"rate {sensor}" for sensor in SENSORS]
    for width in WINDOWS:
        for tag in ("mean", "sd", "change"):
            names.extend(f"{tag} {width}s {sensor}" for sensor in SENSORS)
    names += ["CHT spread"]
    for tag in ("residual", "absolute residual", "mean residual 5s", "sd residual 5s", "residual change 5s",
                "residual 5s", "absolute residual 5s", "residual 30s", "absolute residual 30s"):
        names.extend(f"{tag} {sensor}" for sensor in SENSORS[2:])
    return names
