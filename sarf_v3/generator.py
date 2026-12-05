"""RavenClaw-derived V3 synthetic experiment, separate from inference."""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from .core import DT, ROOT, SEED, SENSORS
from .vendor.ravenclaw import BASELINE, _apply_fault, _apply_thermal_lag, _physics_informed_readings

UPSTREAM = "31591e029f5c18ab3573e1df8999d743851b88e6"
SCENARIOS = ("nominal", "noise", "weak", "combined")
FAULT_MODES = ("none", "overheating", "oil_degradation", "misfire_vibration")
NOISE = [15., .2, 1.5, 5., 1., 1., .05, .15]


def simulate(seed, mission, scenario="nominal"):
    rng = np.random.default_rng(seed)
    shifted = scenario == "combined"
    ambient = rng.uniform(5, 46) if shifted else rng.uniform(15, 40)
    base = BASELINE
    durations = rng.integers([20, 40, 220, 35, 20], [45, 85, 375, 85, 45])
    cruise = rng.uniform(4200, 5200) if shifted else rng.uniform(4600, 5200)
    targets = [rng.uniform(1400, 1650), rng.uniform(5200, 5500), cruise,
               rng.uniform(1900, 2700), rng.uniform(1450, 1700)]
    rpm_set = np.concatenate([np.linspace(a, b, n) for a, b, n in
                              zip([base["rpm_idle"], *targets[:-1]], targets, durations)])
    n = len(rpm_set)
    t = np.arange(n)
    rpm = rpm_set + rng.uniform(15, 70)*np.sin(t/rng.uniform(9, 20))
    pulse = (95 if shifted else 65) * np.sin(t/rng.uniform(3, 8))
    rpm = np.clip(rpm + pulse, 1350, 5530)
    initial = ambient + rng.uniform(0, 35)
    sensor_ambient = ambient + rng.uniform(-2.0, 2.0)*t / n
    cht, egt, _, oil, temp, v, map_inhg = _physics_informed_readings(rpm, ambient)
    load = rng.uniform(-1.6, 1.6) + rng.uniform(.2, 1.5)*np.sin(t/rng.uniform(23, 50))
    map_inhg += load
    # Bounded run offsets and operating-load perturbations are simulation assumptions.
    cht += 1.6*load + rng.normal(0, 4)
    egt += 8*load + rng.normal(0, 14)
    temp += .2*(sensor_ambient-25) + .8*load + rng.normal(0, 2.5)
    oil += -.18*(sensor_ambient-25) + rng.normal(0, 2.2)
    v += .015*load + rng.normal(0, .055)
    onset = int(n * rng.uniform(*( (.18, .72) if shifted else (.28, .58)))) if mission else -1
    severity = rng.uniform(*( (.15, .6) if scenario in ("weak", "combined") else (.55, 1.2))) if mission else 0.
    rate = rng.uniform(*( (.55, 1.95) if shifted else (.85, 1.6)))
    progression = np.zeros(n) if not mission else np.clip((t-onset)/(n-onset), 0, 1)**rate
    injected = severity * progression
    cht, egt, oil, temp, v, map_inhg = _apply_fault(FAULT_MODES[mission], injected, cht, egt, oil, temp, v, map_inhg, rng)
    cht_alpha = base["cht_thermal_alpha"]*rng.uniform(.76, 1.24)
    oil_alpha = base["oil_temp_thermal_alpha"]*rng.uniform(.76, 1.24)
    cht = _apply_thermal_lag(cht, initial, cht_alpha)
    temp = _apply_thermal_lag(temp, initial, oil_alpha)
    # Finite exhaust sensor response shares the same first-order approximation.
    egt = _apply_thermal_lag(egt, egt[0], rng.uniform(.20, .39))
    # Viscosity proxy uses the simulated oil temperature and is absent from classifier inputs.
    oil += np.clip((85-temp)*.075, -2.5, 5)
    x = np.column_stack((rpm, map_inhg, cht, egt, oil, temp, v, sensor_ambient))
    noise_factor = rng.uniform(1.5, 2.4) if scenario in ("noise", "combined") else rng.uniform(.8, 1.2)
    x += rng.normal(size=x.shape)*np.array(NOISE)*noise_factor
    x[:, 6] = np.maximum(.01, x[:, 6])
    label = np.zeros(n, dtype=np.uint8) if not mission else np.where(t >= onset, mission, 0).astype(np.uint8)
    details = {"seed": int(seed), "mission_class": mission, "onset_s": onset, "n": n, "scenario": scenario,
               "severity": severity, "rate_exponent": rate,"ambient_initial_c":ambient,
               "temperature_initial_c": initial,"noise_factor": noise_factor,
               "duration_profile_s": ",".join(map(str,durations))}
    return x.astype(np.float32), label, injected.astype(np.float32), details


def dataset(destination, smoke=False):
    destination.mkdir(parents=True, exist_ok=True)
    counts = (20, 4) if smoke else (400, 96)
    cfg = {"seed": SEED, "robustness_seed": SEED+101, "dt_seconds": DT, "nominal_runs": counts[0],
           "robustness_runs": counts[1], "upstream_commit": UPSTREAM, "noise_sd": NOISE,
           "split": [0.6, 0.2, 0.2], "seed_derivation": "SeedSequence(master, spawn_key=(run_index,))",
           "robustness_scenarios": SCENARIOS}
    manifest = []
    arrays = {"x": [], "y": [], "severity": []}
    rng = np.random.default_rng(SEED+1)
    offset = 0
    for i in range(4):
        count = counts[0]//4
        order = rng.permutation(count)
        partitions = np.empty(count, dtype="<U10")
        for split, points in zip(("train","validation","test"), np.split(order, [3*count//5, 4*count//5])):
            partitions[points] = split
        for j, split in enumerate(partitions):
            run = i*count+j
            seed = np.random.SeedSequence(SEED, spawn_key=(run,)).generate_state(1)[0]
            x,y,s,d = simulate(seed,i)
            manifest.append({**d, "engine_id":run,"split":split,"offset":offset})
            for key, values in zip(arrays,(x,y,s)):
                arrays[key].append(values)
            offset += len(y)
    for j in range(counts[1]):
        seed = np.random.SeedSequence(SEED+101, spawn_key=(j,)).generate_state(1)[0]
        scenario = SCENARIOS[(j//4)%len(SCENARIOS)]
        x,y,s,d = simulate(seed,j%4,scenario)
        manifest.append({**d,"engine_id":counts[0]+j,"split":"robustness","offset":offset})
        for key, values in zip(arrays,(x,y,s)):
            arrays[key].append(values)
        offset += len(y)
    table = pd.DataFrame(manifest)
    verify(table)
    np.savez_compressed(destination/"telemetry.npz", **{k:np.concatenate(v) for k,v in arrays.items()})
    table.to_csv(destination/"split_manifest.csv",index=False)
    (destination/"generation.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    print(f"Generated {len(table)} runs, {offset:,} rows",flush=True)


def verify(table):
    assert table.engine_id.is_unique and table.seed.is_unique
    assert (table.offset.to_numpy() == np.r_[0,table.n.cumsum().to_numpy()[:-1]]).all()
    for split in ("train","validation","test","robustness"):
        assert set(table[table.split==split].mission_class) == {0,1,2,3}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work",type=type(ROOT),default=ROOT)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    dataset(a.work,a.smoke)


if __name__=="__main__":
    main()
