"""Healthy-only grey-box fitting and causal feature extraction."""

import numpy as np
from scipy.optimize import lsq_linear
from numpy.lib.stride_tricks import sliding_window_view

from .core import HORIZONS, SENSORS, TARGETS, WINDOWS

THERMAL = (2,3,5)
# For specialist isolation, a residual depends only on that specialist's sensor inputs.
CONTROL = {2:(0,1,7),3:(0,1),4:(0,5,7),5:(0,7),6:(0,1)}
SCALE = np.array([5500,28,120,800,60,110,1,40.])
SPECIALISTS = ((0,1,2,3,7),(0,4,5,7),(0,1,3,6))


def design(x, target):
    controls = CONTROL[target]
    return np.column_stack((x[:, controls]/SCALE[list(controls)], np.ones(len(x))))


def forecast(x, reference, horizon):
    result = np.full((len(x),len(TARGETS)),np.nan)
    if len(x) <= horizon:
        return result
    for j,target in enumerate(TARGETS):
        coef, pole = reference["coefficients"][j]
        drive = design(x,target) @ coef
        if target not in THERMAL:
            if horizon == 1:
                result[1:,j] = drive[:-1]
            continue
        current = x[:-horizon,target]*pole**horizon
        for lag in range(1,horizon+1):
            current += drive[horizon-lag:len(x)-lag]*pole**(lag-1)
        result[horizon:,j] = current
    return result


def fit_reference(normals):
    coefficients = []
    for target in TARGETS:
        controls = np.concatenate([design(x[:-1],target) for x in normals])
        truth = np.concatenate([x[1:,target] for x in normals])
        pole = 0.
        if target in THERMAL:
            observed = np.concatenate([x[:-1,target] for x in normals])
            controls = np.column_stack((controls,observed/SCALE[target]))
            fitted = lsq_linear(controls,truth,bounds=(
                [-np.inf]*(controls.shape[1]-1)+[.01*SCALE[target]],
                [np.inf]*(controls.shape[1]-1)+[.995*SCALE[target]]))
            if not fitted.success:
                raise RuntimeError("Thermal fit failed")
            coeff = fitted.x[:-1]
            pole = fitted.x[-1]/SCALE[target]
        else:
            coeff = np.linalg.lstsq(controls,truth,rcond=None)[0]
        coefficients.append((coeff,pole))
    reference = {"coefficients":coefficients}
    for h in HORIZONS:
        err = np.concatenate([(x[:,TARGETS]-forecast(x,reference,h))[h:] for x in normals])
        if h>1:
            err[:,[2,4]] = 0
        median = np.median(err,axis=0)
        scale = np.maximum(np.median(np.abs(err-median),axis=0)*1.4826,1e-3)
        reference[h] = (median,scale)
    return reference


def trailing(values,w,stat):
    result = np.full(len(values),np.nan)
    if len(values)>=w:
        samples = sliding_window_view(values,w)
        if stat=="mean":
            result[w-1:] = samples.mean(axis=1)
        else:
            result[w-1:] = samples.std(axis=1)
    return result


def extract(raw, reference):
    x = np.asarray(raw,dtype=float)
    raw_blocks = []
    derived = []
    raw_names = []
    derived_names = []
    raw_sources = []
    phys_sources = []

    def raw_feature(col, text, i):
        raw_blocks.append(col)
        raw_names.append(text)
        raw_sources.append(frozenset([i]))

    def physics_feature(col, text, i):
        derived.append(col)
        derived_names.append(text)
        phys_sources.append(frozenset([i,*CONTROL[i]]))

    for i,sensor in enumerate(SENSORS):
        series = x[:,i]
        raw_feature(series,sensor,i)
        for w in WINDOWS:
            raw_feature(trailing(series,w,"mean"),f"{sensor} mean {w}s",i)
            raw_feature(trailing(series,w,"std"),f"{sensor} sd {w}s",i)
            delta = np.full(len(x),np.nan)
            delta[w:] = (series[w:]-series[:-w])/w
            raw_feature(delta,f"{sensor} slope {w}s",i)
    expected = {h:forecast(x,reference,h) for h in HORIZONS}
    for h,pred in expected.items():
        for j,i in enumerate(TARGETS):
            if h>1 and i not in THERMAL:
                continue
            name = f"{SENSORS[i]} residual {h}s"
            resid = x[:,i]-pred[:,j]
            med,sd = reference[h]
            z = (resid-med[j])/sd[j]
            for tag,series in [("signed",resid),("absolute",np.abs(resid)),("normalized",z),
                ("mean5",trailing(z,5,"mean")),("mean15",trailing(z,15,"mean")),
                ("sd15",trailing(z,15,"sd")),("mean30",trailing(z,30,"mean")),
                ("positive15",trailing(np.maximum(z,0),15,"mean")),
                ("negative15",trailing(np.maximum(-z,0),15,"mean"))]:
                physics_feature(series,f"{name} {tag}",i)
    return (np.column_stack(raw_blocks+derived).astype(np.float32),
            raw_names+derived_names, raw_sources+phys_sources, expected)


def masks(sources,width):
    return [[i for i, dep in enumerate(sources[:width]) if dep <= set(allowed)] for allowed in SPECIALISTS]
