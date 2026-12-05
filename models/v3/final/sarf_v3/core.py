"""Shared engine telemetry contract and experimental paths."""

from pathlib import Path

import numpy as np

SENSORS = ("rpm", "map_inhg", "cht_c", "egt_c", "oil_press_psi", "oil_temp_c", "vibration_g", "ambient_c")
UNITS = ("rev/min", "inHg absolute", "°C", "°C", "psi", "°C", "g", "°C")
TARGETS = (2, 3, 4, 5, 6)
CLASSES = ("Normal", "Overheating / thermal degradation", "Lubrication degradation", "Misfire-related vibration anomaly")
SEED = 20261205
DT = 1
WINDOWS = (5, 15, 30)
HORIZONS = (1, 15)
HISTORY = max(WINDOWS) + max(HORIZONS)
ROOT = Path("sarf_v3/work")
FINAL = Path("models/v3/final")
REPORTS = Path("reports/v3")


def intervals(active):
    return np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
