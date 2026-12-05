"""Portable prediction, finite-state alarm logic and streaming telemetry."""

from collections import deque
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .core import CLASSES, HISTORY, SENSORS, TARGETS
from .features import extract

FUSION_INPUT = tuple(f"global:{c}" for c in range(4)) + ("thermal","lubrication","combustion")


def scores(models, x, variant):
    parts = {}
    if variant in ("M1","M3"):
        parts["rf"] = models["rf"].predict_proba(x)
    if variant not in ("M1",):
        parts["global"] = models["global"].predict_proba(x)
    if variant in ("M4","M5","A1"):
        parts["specialists"] = np.column_stack([model.predict_proba(x[:,idx])[:,1]
                                               for model,idx in models["specialists"]])
    if variant=="M1":
        return parts["rf"],parts
    if variant=="M2":
        return parts["global"],parts
    extended = parts["rf"] if variant=="M3" else parts["specialists"]
    return models["fusion"].predict_proba(np.column_stack((parts["global"],extended))),parts


class Alarm:
    def __init__(self, policy):
        self.policy = policy
        self.reset()

    def reset(self):
        self.previous = 0
        self.age = 0
        self.pending = 0
        self.streak = 0

    def update(self,p):
        if p is None:
            self.reset()
            return None
        if self.policy is None:
            return int(p.argmax())
        ratio = p[1:]/self.policy["thresholds"]
        candidate = int(ratio.argmax()+1) if ratio.max()>=1 else 0
        self.streak = self.streak+1 if candidate and candidate==self.pending else int(candidate!=0)
        self.pending = candidate
        if self.streak>=self.policy["confirm"]:
            self.previous,self.age = candidate,0
        elif self.previous and ratio[self.previous-1]>=.72 and self.age<self.policy["hold"]:
            self.age += 1
        else:
            self.previous,self.age = 0,0
        return self.previous


def decisions(prob, groups, policy):
    if policy is None:
        return prob.argmax(axis=1)
    # All runs have compact scored intervals. A gap, if present, must be a new segment.
    alarm = Alarm(policy)
    out = np.zeros(len(prob),dtype=np.uint8)
    for i,row in enumerate(prob):
        if i==0 or groups[i]!=groups[i-1]:
            alarm.reset()
        out[i] = alarm.update(row)
    return out


def nullable(values,names):
    return {name:float(v) if np.isfinite(v) else None for name,v in zip(names,values)}


class AeroTwin:
    def __init__(self, artifact):
        self.artifact = artifact
        self.alarm = Alarm(artifact["policy"])
        self.reset()

    @classmethod
    def load(cls,model_directory):
        directory = Path(model_directory)
        metadata = json.loads((directory/"metadata.json").read_text(encoding="utf-8"))
        with (directory/"aero_twin.joblib").open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest()!=metadata["sha256"]:
                raise ValueError("Artifact integrity check failed")
            stream.seek(0)
            return cls(joblib.load(stream))

    def reset(self):
        self.history = deque(maxlen=HISTORY)
        self.count = 0
        self.alarm.reset()

    def update(self, readings):
        if not hasattr(readings,"get"):
            raise TypeError("Supply a mapping keyed by sensor name")
        try:
            item = np.array([readings.get(s) for s in SENSORS],dtype=float)
        except (TypeError,ValueError) as error:
            raise ValueError("Sensor readings must be numeric or missing") from error
        if item.shape!=(len(SENSORS),):
            raise ValueError("Sensor readings must be scalars")
        item[~np.isfinite(item)] = np.nan
        self.history.append(item)
        self.count+=1
        matrix,_,_,forecast = extract(np.array(self.history),self.artifact["reference"])
        width = self.artifact["width"]
        valid = self.count>=HISTORY and np.isfinite(matrix[-1]).all()
        prob, parts = scores(self.artifact["models"],matrix[-1:,:width],self.artifact["variant"]) if valid else (None,{})
        cls = self.alarm.update(prob[0] if valid else None)
        expected = forecast[1][-1]
        names = [SENSORS[i] for i in TARGETS]
        global_prob = parts.get("global",parts.get("rf"))
        specialist = parts.get("specialists")
        return {"observed":nullable(item,SENSORS),"healthy_prediction":nullable(expected,names),
                "residuals":nullable(item[list(TARGETS)]-expected,names),
                "global_scores":nullable(global_prob[0],CLASSES) if global_prob is not None else None,
                "thermal_score":float(specialist[0,0]) if specialist is not None else None,
                "lubrication_score":float(specialist[0,1]) if specialist is not None else None,
                "combustion_score":float(specialist[0,2]) if specialist is not None else None,
                "fused_scores":nullable(prob[0],CLASSES) if valid else None,
                "category":CLASSES[cls] if cls is not None else None,"class":cls,
                "alarm":bool(cls) if cls is not None else None,"warm_up":self.count<HISTORY,
                "data_quality":"ok" if valid else ("missing_history" if np.isnan(self.history).any() else "warm_up"),
                "probabilities_calibrated":False}

    def replay(self,samples):
        self.reset()
        for sample in samples:
            yield self.update(sample)

    def replay_csv(self,path):
        return self.replay(pd.read_csv(path,usecols=list(SENSORS)).to_dict("records"))
