"""Streaming and offline inference for a trusted local AERO-TWIN model."""

import hashlib
import json
from collections import deque
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .advanced import F3, extract, on_v1_population, public_probs
from .alarm import Alarm, Policy
from .data import CLASSES, read_flight
from .physics import BUFFER, WARMUP, eligible


def nullable(values):
    return [float(v) if np.isfinite(v) else None for v in values]


class AeroTwin:
    def __init__(self, artifact):
        self.classifier = artifact["classifier"]
        self.coefficients = artifact["coefficients"]
        self.width = artifact["width"]
        self.class_names = artifact["classes"]
        self.extended = artifact.get("configuration") == "F4"
        self.alarm = Alarm(Policy(**artifact["policy"])) if "policy" in artifact else None
        self.reset()

    @classmethod
    def load(cls, model_directory):
        """Load a joblib artifact created locally by the training command."""
        directory = Path(model_directory)
        path = directory / "aero_twin.joblib"
        manifest = directory / "metadata.json"
        with path.open("rb") as stream:
            if manifest.is_file():
                meta = json.loads(manifest.read_text(encoding="utf-8"))
                if hashlib.file_digest(stream, "sha256").hexdigest() != meta["sha256"]:
                    raise ValueError("Final model checksum differs from its metadata")
                stream.seek(0)
            artifact = joblib.load(stream)
        classifier = artifact["classifier"]
        estimators = classifier if isinstance(classifier, tuple) else (classifier,)
        for estimator in estimators:
            if hasattr(estimator, "get_params") and "n_jobs" in estimator.get_params(deep=False):
                estimator.set_params(n_jobs=1)
        return cls(artifact)

    def reset(self):
        self.history = deque(maxlen=BUFFER)
        self.count = 0
        if self.alarm:
            self.alarm.reset()

    def update(self, rpm, fuel_flow, cht):
        sample = np.asarray([rpm, fuel_flow, *cht], dtype=float)
        if sample.shape != (6,):
            raise ValueError("Provide RPM, fuel flow, and four CHT channels; use None for missing values")
        sample[~np.isfinite(sample)] = np.nan
        self.history.append(sample)
        self.count += 1
        matrix, preds, residual = extract(np.asarray(self.history), self.coefficients, self.extended)
        ready = bool(eligible(matrix[-1:, :F3])[0])
        inputs = on_v1_population(matrix[-1:])[:, :self.width]
        probs = public_probs(self.classifier, inputs)[0] if ready else None
        if self.alarm:
            probs = probs.astype(np.float32) if probs is not None else None
            prediction = self.alarm.update(probs)
        else:
            prediction = int(self.classifier.classes_[probs.argmax()]) if ready else None
        has_missing = bool(np.isnan(np.asarray(self.history)[-WARMUP - 1:]).any())
        residuals = np.where(np.isfinite(sample[2:]), residual[-1], np.nan)
        return {
            "observed_rpm": nullable(sample[:1])[0],
            "observed_fuel_flow": nullable(sample[1:2])[0],
            "observed_cht": nullable(sample[2:]),
            "predicted_cht": nullable(preds[1][-1]),
            "thermal_residuals": nullable(residuals),
            "class": prediction,
            "class_name": self.class_names[prediction] if ready else None,
            "anomaly": prediction != 0 if ready else None,
            "probabilities": dict(zip(CLASSES, probs.tolist())) if ready else None,
            "probabilities_calibrated": False,
            "anomaly_score": float(probs[1:].sum()) if ready else None,
            "warm_up": self.count <= WARMUP,
            "data_quality": "unavailable" if not ready else ("filled_history" if has_missing else "ok"),
        }

    def replay_csv(self, path):
        self.reset()
        with threadpool_limits(limits=2):
            for rpm, fuel, *cht in read_flight(path):
                yield self.update(rpm, fuel, cht)




