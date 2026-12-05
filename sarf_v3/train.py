"""Train grouped OOF stacks and freeze V3 selection before evaluating test runs."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from .core import CLASSES, DT, FINAL, HISTORY, REPORTS, ROOT, SEED, SENSORS, UNITS
from .features import extract, fit_reference, masks
from .generator import dataset, verify
from .inference import FUSION_INPUT, decisions, scores

EXPERIMENTS = ("M1","M2","M3","M4","M5","A1")
EXPERIMENT_NAMES = {"M1":"Random Forest","M2":"Histogram Gradient Boosting","M3":"Conventional stacking",
    "M4":"SARF (argmax)","M5":"SARF (alarm policy)","A1":"SARF without residuals"}
RAW_WIDTH = len(SENSORS)*10
TARGET_DETECTOR_RECALL = .80


def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")


def read(work):
    table = pd.read_csv(work/"split_manifest.csv")
    verify(table)
    with np.load(work/"telemetry.npz",allow_pickle=False) as ar:
        arrays = dict(ar)
    return table,arrays


def slice_run(row):
    return slice(row.offset,row.offset+row.n)


def build_features(table, arrays, reference, cache_path, stride=1):
    if cache_path.exists():
        with np.load(cache_path,allow_pickle=False) as source:
            return dict(source)
    chunks = {k:[] for k in ("x","y","severity","group","second")}
    for row in table.itertuples():
        s = slice_run(row)
        matrix,*_ = extract(arrays["x"][s],reference)
        keep = np.arange(HISTORY-1,len(matrix),stride)
        assert np.isfinite(matrix[keep]).all()
        for k,v in (("x",matrix[keep]),("y",arrays["y"][s][keep]),("severity",arrays["severity"][s][keep]),
                    ("group",np.full(len(keep),row.engine_id)),("second",keep)):
            chunks[k].append(v)
    out = {k:np.concatenate(v) for k,v in chunks.items()}
    np.savez(cache_path,**out)
    return out


def forests(seed, smoke, specialist=False):
    return RandomForestClassifier(n_estimators=8 if smoke else (40 if specialist else 52),
                                  max_depth=11 if specialist else 13,min_samples_leaf=7,
                                  max_features="sqrt",random_state=seed,n_jobs=2,class_weight="balanced_subsample")


def base_models(data,sources,raw_only,smoke):
    cols = RAW_WIDTH if raw_only else data["x"].shape[1]
    x,y = data["x"][:,:cols],data["y"]
    start = time.perf_counter()
    hgb = HistGradientBoostingClassifier(max_iter=15 if smoke else 105,max_leaf_nodes=25,
            min_samples_leaf=25,early_stopping=False,l2_regularization=2.,class_weight="balanced",random_state=SEED).fit(x,y)
    times = {"global":time.perf_counter()-start}
    specialized = []
    start = time.perf_counter()
    for cls,cols in enumerate(masks(sources,cols),start=1):
        model = forests(SEED+cls,smoke,specialist=True).fit(x[:,cols],y==cls)
        specialized.append((model,cols))
    times["specialists"] = time.perf_counter()-start
    models = {"global":hgb,"specialists":specialized}
    if not raw_only:
        start = time.perf_counter()
        models["rf"] = forests(SEED,smoke).fit(x,y)
        times["rf"] = time.perf_counter()-start
    return models,times


def base_prob(models,x):
    result = {"global":models["global"].predict_proba(x),
              "specialists":np.column_stack([model.predict_proba(x[:,idx])[:,1]
                                             for model,idx in models["specialists"]])}
    if "rf" in models:
        result["rf"] = models["rf"].predict_proba(x)
    return result


def get_reference(rows,arrays):
    normals = rows[rows.mission_class==0]
    return fit_reference([arrays["x"][slice_run(row)] for row in normals.itertuples()])


def make_fusions(d):
    y = d["y"]
    return {name:LogisticRegression(C=1.,max_iter=250,class_weight="balanced",random_state=SEED).fit(
                       np.column_stack((d["raw_global" if name=="A1" else "global"],d[key])),y)
            for name,key in (("M3","rf"),("M4","specialists"),("A1","raw_specialists"))}


def fit(work,table,arrays,smoke):
    storage = work/"trained.joblib"
    if storage.exists():
        return joblib.load(storage)
    cache = work/"cache"
    train = table[table.split=="train"].reset_index(drop=True)
    names = None
    oof = []
    times = []
    audited = []
    splits = StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED)
    for i,(fit_idx,held_idx) in enumerate(splits.split(train,train.mission_class)):
        a,b = train.iloc[fit_idx],train.iloc[held_idx]
        assert set(a.engine_id).isdisjoint(b.engine_id)
        audited.append({"fit":a.engine_id.tolist(),"held":b.engine_id.tolist(),
                        "reference_normal_ids":a[a.mission_class==0].engine_id.tolist()})
        path = cache/f"fold{i}_oof.joblib"
        if path.exists():
            fold,clock,names,sources = joblib.load(path)
        else:
            reference = get_reference(a,arrays)
            _,names,sources,_ = extract(arrays["x"][:HISTORY+2],reference)
            training = build_features(a,arrays,reference,cache/f"fold{i}_train.npz",stride=3)
            held = build_features(b,arrays,reference,cache/f"fold{i}_held.npz",stride=3)
            models,clock = base_models(training,sources,False,smoke)
            raw,raw_clock = base_models(training,sources,True,smoke)
            probs = base_prob(models,held["x"])
            ablation = base_prob(raw,held["x"][:,:RAW_WIDTH])
            fold = {"group":held["group"],"y":held["y"],**probs,
                    "raw_global":ablation["global"],"raw_specialists":ablation["specialists"]}
            clock["raw"] = sum(raw_clock.values())
            joblib.dump((fold,clock,names,sources),path,compress=2)
        times.append(clock)
        oof.append(fold)
        print(f"OOF fold {i+1}/3: {len(fold['y']):,} rows, {sum(clock.values()):.1f}s fits",flush=True)
    data = {k:np.concatenate([row[k] for row in oof]) for k in oof[0]}
    assert len(set(np.concatenate([f["group"] for f in oof])))==len(train)
    for i,record in enumerate(audited):
        assert set(np.unique(oof[i]["group"]))==set(record["held"])
    if sorted(g for fold in audited for g in fold["held"]) != sorted(train.engine_id):
        raise RuntimeError("OOF coverage mismatch")
    start = time.perf_counter()
    fusion = make_fusions(data)
    fusion_seconds = time.perf_counter()-start
    reference = get_reference(train,arrays)
    training = build_features(train,arrays,reference,cache/"train_final.npz",stride=3)
    models,clock = base_models(training,sources,False,smoke)
    raw,raw_clock = base_models(training,sources,True,smoke)
    bundle = {"reference":reference,"models":models,"raw":raw,"fusion":fusion,"names":names,"sources":sources,
              "oof_summary":audited,"training_rows":len(training["y"]),"oof_rows":len(data["y"]),
              "fit_seconds":clock,"ablation_fit_seconds":raw_clock,"oof_fit_seconds":times,"fusion_seconds":fusion_seconds}
    joblib.dump(bundle,storage,compress=2)
    print(f"Final fits: {sum(clock.values())+sum(raw_clock.values()):.1f}s",flush=True)
    return bundle


def candidate(bundle,name):
    key = "M4" if name=="M5" else name
    raw = key=="A1"
    base = bundle["raw"] if raw else bundle["models"]
    keys = {"M1":("rf",),"M2":("global",),"M3":("rf","global"),
            "M4":("global","specialists"),"A1":("global","specialists")}[key]
    models = {k:base[k] for k in keys}
    if key in bundle["fusion"]:
        models["fusion"] = bundle["fusion"][key]
    return {"variant":name,"reference":bundle["reference"],"models":models,"policy":None,
            "width":RAW_WIDTH if raw else len(bundle["names"])}


def optimize_policy(prob,data,table):
    from .evaluation import evaluate
    expected = evaluate(prob.argmax(axis=1),prob,data,table,details=False)
    grid = []
    p = ((.36,.40,.46),(.5,.5,.5),(.55,.55,.55),(.62,.62,.65),(.69,.69,.75),(.77,.77,.84),
         (.50,.43,.50),(.56,.44,.62),(.60,.47,.70),(.48,.55,.66),(.44,.45,.61))
    for limits in p:
        for confirm,hold in ((1,0),(2,2),(3,3)):
            policy = {"thresholds":list(limits),"confirm":confirm,"hold":hold}
            decision = decisions(prob,data["group"],policy)
            m = evaluate(decision,prob,data,table,details=False)
            grid.append((m,policy))
    minimum_event = min(.95,expected["event_recall"]*.90)
    eligible = [(m,p) for m,p in grid if m["event_recall"]>=minimum_event and m["false_starts_per_hour"]<=5.]
    if eligible:
        best = max(eligible,key=lambda row:(row[0]["macro_f1"],row[0]["event_recall"],-row[0]["false_starts_per_hour"]))
    else:
        best = max(grid,key=lambda row:utility(row[0]))
    return best[1],[{**m,"policy":p} for m,p in grid]


def utility(m):
    return m["macro_f1"]+.10*m["event_recall"]+.10*m["binary_f1"]-.008*min(m["false_starts_per_hour"],40)


def validation(work,table,arrays,bundle):
    from .evaluation import evaluate
    val_table = table[table.split=="validation"]
    val = build_features(val_table,arrays,bundle["reference"],work/"cache/validation.npz")
    results = {}
    archive = {}
    sweep = None
    for name in EXPERIMENTS:
        artifact = candidate(bundle,name)
        p = archive["M4"] if name=="M5" else scores(artifact["models"],val["x"][:,:artifact["width"]],name)[0]
        archive[name] = p
        if name=="M5":
            policy,sweep = optimize_policy(p,val,val_table)
            artifact["policy"] = policy
        prediction = decisions(p,val["group"],artifact["policy"])
        results[name] = evaluate(prediction,p,val,val_table)
        results[name]["policy"] = artifact["policy"]
    allowed = [k for k in EXPERIMENTS if k!="A1"]
    eligible = [k for k in allowed if results[k]["false_starts_per_hour"]<=5 and results[k]["event_recall"]>=TARGET_DETECTOR_RECALL]
    selected = max(eligible or allowed,key=lambda k:utility(results[k]))
    dump(work/"selection.json",{"selected":selected,"validation":results,"alarm_sweep":sweep,
         "selection_rule":"Among M1-M5, require <=5 false starts/h, >=0.80 event recall if attainable; maximize macro F1 + 0.1*event recall + 0.1*binary F1 - 0.008*min(false starts/h,40)."})
    print(f"Frozen on validation: {selected} / {EXPERIMENT_NAMES[selected]}",flush=True)


def package(work,bundle,final):
    selected = json.loads((work/"selection.json").read_text(encoding="utf-8"))
    name = selected["selected"]
    art = candidate(bundle,name)
    art["policy"] = selected["validation"][name]["policy"]
    for model in art["models"].values():
        if isinstance(model,list):
            for estimator,_ in model:
                estimator.set_params(n_jobs=1)
        elif "n_jobs" in model.get_params(deep=False):
            model.set_params(n_jobs=1)
    final.mkdir(parents=True,exist_ok=True)
    joblib.dump(art,final/"aero_twin.joblib",compress=3)
    modules = final/"sarf_v3"
    modules.mkdir(exist_ok=True)
    for filename in ("__init__.py","core.py","features.py","inference.py"):
        shutil.copy2(Path(__file__).with_name(filename),modules/filename)
    dep = {k:importlib.metadata.version(k) for k in ("numpy","pandas","scipy","scikit-learn","joblib","threadpoolctl")}
    (final/"requirements.txt").write_text("".join(f"{k}=={v}\n" for k,v in dep.items()),encoding="ascii")
    dump(final/"metadata.json",{"variant":name,"model":EXPERIMENT_NAMES[name],"classes":CLASSES,"sensors":dict(zip(SENSORS,UNITS)),
            "sampling_interval_s":DT,"history_samples":HISTORY,"policy":art["policy"],"features":bundle["names"][:art["width"]],
            "specialist_feature_indices":[col for _,col in art["models"].get("specialists",[])],
            "fusion_inputs":FUSION_INPUT if name in ("M4","M5") else
             [f"{head}:{c}" for head in ("global","rf") for c in range(4)] if name=="M3" else [],
            "probabilities_calibrated":False,"working_dependencies":dep,
            "sha256":hashlib.sha256((final/"aero_twin.joblib").read_bytes()).hexdigest()})
    return art


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--work",type=Path)
    p.add_argument("--final",type=Path)
    p.add_argument("--reports",type=Path)
    a=p.parse_args()
    work=a.work or (ROOT/"smoke" if a.smoke else ROOT/"main")
    final=a.final or (work/"package" if a.smoke else FINAL)
    reports=a.reports or (work/"reports" if a.smoke else REPORTS)
    with threadpool_limits(limits=2):
        if not (work/"generation.json").exists():
            dataset(work,a.smoke)
        table,arrays=read(work)
        (work/"cache").mkdir(exist_ok=True)
        bundle=fit(work,table,arrays,a.smoke)
        if not (work/"selection.json").exists():
            validation(work,table,arrays,bundle)
        package(work,bundle,final)
        from .evaluation import run
        run(work,final,reports,smoke=a.smoke)


if __name__=="__main__":
    main()
