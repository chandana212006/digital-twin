"""Operational evaluation, run bootstrap, package replay and frozen predictions."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from .core import CLASSES, DT, FINAL, HISTORY, REPORTS, ROOT, SEED, SENSORS, TARGETS, intervals
from .features import HORIZONS, forecast
from .inference import AeroTwin, decisions, scores
from .train import EXPERIMENTS, EXPERIMENT_NAMES, base_prob, build_features, candidate, dump, read, slice_run


def ratio(a,b):
    return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=np.asarray(b)!=0)


def f1(matrix):
    return ratio(2*np.diagonal(matrix,axis1=-2,axis2=-1),matrix.sum(axis=-1)+matrix.sum(axis=-2)).mean(axis=-1)


def evaluate(pred,prob,data,table,details=True):
    y = data["y"]
    group = data["group"]
    alarm = pred>0
    cm = np.bincount(y.astype(int)*4+pred,minlength=16).reshape(4,4)
    per_recall = ratio(cm.diagonal(),cm.sum(axis=1))
    true = y>0
    tp,fp,fn = int((alarm&true).sum()),int((alarm&~true).sum()),int((~alarm&true).sum())
    normal_s = int((~true).sum())*DT
    boundary = np.r_[True, np.diff(group)!=0]
    starts = alarm & (boundary | ~np.r_[False,alarm[:-1]])
    breaks = np.flatnonzero(np.r_[boundary,True])
    positions = {g:(i,j) for i,j,g in zip(breaks[:-1],breaks[1:],group[breaks[:-1]])}
    events = table[table.onset_s>=0]
    delays = []
    correct = 0
    for row in events.itertuples():
        i,j = positions[row.engine_id]
        eligible = (data["second"][i:j]>=row.onset_s)
        hits = np.flatnonzero(alarm[i:j] & eligible)
        if len(hits):
            delays.append(int((data["second"][i+hits[0]]-row.onset_s)*DT))
        correct += bool(((pred[i:j]==row.mission_class) & eligible).any())
    result = {"macro_f1":float(f1(cm)),"accuracy":float(cm.trace()/len(y)),"balanced_accuracy":float(per_recall.mean()),
        "binary_f1":2*tp/max(1,2*tp+fp+fn),"binary_precision":tp/max(1,tp+fp),"binary_recall":tp/max(1,tp+fn),
        "false_starts_per_hour":float((starts&~true).sum()*3600/normal_s),"normal_alarm_fraction":fp/max(1,tp*0+(~true).sum()),
        "event_recall":len(delays)/max(1,len(events)),"correct_category_event_recall":correct/max(1,len(events)),
        "missed_events":len(events)-len(delays),"events":len(events),"false_starts":int((starts&~true).sum()),
        "normal_hours":normal_s/3600,"median_delay_s":float(np.median(delays)) if delays else None,
        "p90_delay_s":float(np.percentile(delays,90)) if delays else None,"confusion":cm.tolist()}
    if details:
        result["classes"] = {name:{"precision":float(ratio(cm.diagonal(),cm.sum(axis=0))[i]),
            "recall":float(per_recall[i]),"f1":float(ratio(2*cm.diagonal(),cm.sum(axis=0)+cm.sum(axis=1))[i]),
            "average_precision":float(average_precision_score(y==i,prob[:,i])),"support":int(cm.sum(axis=1)[i])}
            for i,name in enumerate(CLASSES)}
        result["severity"] = {}
        for lo,hi in ((0,.1),(.1,.3),(.3,.6),(.6,2)):
            ok = true&(data["severity"]>=lo)&(data["severity"]<hi)
            n = int(ok.sum())
            result["severity"][f"{lo:g}–{hi:g}"] = {"n":n,"binary_recall":float(alarm[ok].mean()) if n else None,
                    "correct_category_recall":float((pred[ok]==y[ok]).mean()) if n else None}
    return result


def bootstrap(predictions,data):
    groups,inv = np.unique(data["group"],return_inverse=True)
    count = len(groups)
    weights = np.random.default_rng(SEED).multinomial(count,np.full(count,1/count),size=1000)
    totals = {}
    for name,pred in predictions.items():
        m = np.bincount(inv*16+data["y"].astype(int)*4+pred,minlength=count*16).reshape(count,16)
        totals[name] = f1((weights@m).reshape(-1,4,4))
    return {"macro_f1_95":{k:np.percentile(v,[2.5,97.5]).tolist() for k,v in totals.items()},
            "paired_M4_minus_M3_95":np.percentile(totals["M4"]-totals["M3"],[2.5,97.5]).tolist()}


def healthy(table,arrays,reference):
    result = {}
    for h in HORIZONS:
        true,model,persist = [],[],[]
        for row in table[table.mission_class==0].itertuples():
            x = arrays["x"][slice_run(row)]
            true.append(x[h:,TARGETS]); model.append(forecast(x,reference,h)[h:]); persist.append(x[:-h,TARGETS])
        actual = np.concatenate(true)
        result[str(h)] = {}
        for i,target in enumerate(TARGETS):
            measured = np.concatenate(model)[:,i]
            if not np.isfinite(measured).any():
                continue
            vals = {}
            for name,p in (("reference",measured),("persistence",np.concatenate(persist)[:,i])):
                err = actual[:,i]-p
                vals[name] = {"mae":float(np.abs(err).mean()),"rmse":float(np.sqrt((err*err).mean()))}
            result[str(h)][SENSORS[target]]=vals
    return result


def representative(table,cls):
    rows = table[table.mission_class==cls].copy()
    return rows.assign(distance=(rows.n-rows.n.median()).abs()).sort_values(["distance","engine_id"]).iloc[0]


def verify_replay(final,x,artifact):
    twin = AeroTwin.load(final)
    from .features import extract
    fm,*_ = extract(x,artifact["reference"])
    m = fm[HISTORY-1:,:artifact["width"]]
    p,_ = scores(artifact["models"],m,artifact["variant"])
    plan = decisions(p,np.zeros(len(p)),artifact["policy"])
    start = time.perf_counter()
    outcomes = list(twin.replay(dict(zip(SENSORS,row)) for row in x))
    delay = 1000*(time.perf_counter()-start)/len(x)
    result = outcomes[HISTORY-1:]
    assert all(r["class"] is None for r in outcomes[:HISTORY-1])
    assert [r["class"] for r in result]==plan.tolist()
    actual = np.asarray([list(r["fused_scores"].values()) for r in result])
    np.testing.assert_allclose(actual,p,atol=1e-7,rtol=1e-6)
    return {"rows":len(x),"scored":len(p),"end_to_end_ms_per_sample":delay,
            "max_abs_probability_delta":float(np.abs(actual-p).max()),"class_parity":True},outcomes


def run(work,final,reports,smoke=False):
    reports.mkdir(parents=True,exist_ok=True)
    table,arrays = read(work)
    bundle = joblib.load(work/"trained.joblib")
    selection = json.loads((work/"selection.json").read_text(encoding="utf-8"))
    test_table = table[table.split=="test"]
    test = build_features(test_table,arrays,bundle["reference"],work/"cache/test.npz")
    result = {}
    preds = {}
    saved_probs = {}
    t = time.perf_counter()
    p = base_prob(bundle["models"],test["x"])
    base_batch = (time.perf_counter()-t)*1000/len(test["y"])
    raw = base_prob(bundle["raw"],test["x"][:,:candidate(bundle,"A1")["width"]])
    for name in EXPERIMENTS:
        art = candidate(bundle,name)
        art["policy"] = selection["validation"][name]["policy"]
        if name=="M1":
            prob=p["rf"]
        elif name=="M2":
            prob=p["global"]
        elif name=="M5":
            prob=saved_probs["M4"]
        else:
            context=raw if name=="A1" else p
            extension="rf" if name=="M3" else "specialists"
            prob=art["models"]["fusion"].predict_proba(np.column_stack((context["global"],context[extension])))
        pred = decisions(prob,test["group"],art["policy"])
        preds[name] = pred
        saved_probs[name] = prob
        result[name] = evaluate(pred,prob,test,test_table)
        result[name]["policy"] = art["policy"]
        result[name]["label"] = EXPERIMENT_NAMES[name]
        model_path = work/f"{name}.joblib"
        joblib.dump(art,model_path,compress=3)
        result[name]["serialized_bytes"] = model_path.stat().st_size
    np.savez_compressed(work/"test_predictions.npz",**{f"{n}_classes":x for n,x in preds.items()},
                       **{f"{n}_prob":p for n,p in saved_probs.items()},y=test["y"],group=test["group"],second=test["second"])
    final_art = joblib.load(final/"aero_twin.joblib")
    robustness_table = table[table.split=="robustness"]
    robust = build_features(robustness_table,arrays,bundle["reference"],work/"cache/robust.npz")
    scenarios = {}
    for scenario, subset in robustness_table.groupby("scenario"):
        keep = np.isin(robust["group"],subset.engine_id)
        d = {k:v[keep] for k,v in robust.items()}
        prob,_ = scores(final_art["models"],d["x"][:,:final_art["width"]],final_art["variant"])
        pred = decisions(prob,d["group"],final_art["policy"])
        scenarios[scenario] = evaluate(pred,prob,d,subset)
    row = representative(test_table,1)
    raw_run = arrays["x"][slice_run(row)]
    replay, outcomes = verify_replay(final,raw_run,final_art)
    replay["engine_id"]=int(row.engine_id)
    with (reports/"representative_replay.jsonl").open("w",encoding="utf-8") as stream:
        for i,r in enumerate(outcomes):
            stream.write(json.dumps({"second":i,**r},allow_nan=False)+"\n")
    summary = {"smoke":smoke,"selected":selection["selected"],"test":result,"validation":selection["validation"],
        "selection_rule":selection["selection_rule"],"alarm_sweep":selection["alarm_sweep"],
        "bootstrap":bootstrap(preds,test),"scenarios":scenarios,"forecast":healthy(test_table,arrays,bundle["reference"]),
        "fit_seconds":bundle["fit_seconds"],"ablation_fit_seconds":bundle["ablation_fit_seconds"],
        "fusion_seconds":bundle["fusion_seconds"],"oof_fit_seconds":bundle["oof_fit_seconds"],
        "oof_summary":bundle["oof_summary"],"training_rows":bundle["training_rows"],"oof_rows":bundle["oof_rows"],
        "total_rows":len(arrays["y"]),"run_counts":table.split.value_counts().to_dict(),"sample_counts":{},
        "test_eligible":len(test["y"]),"replay":replay,"base_shared_batch_ms_per_sample":base_batch,
        "model_bytes":(final/"aero_twin.joblib").stat().st_size,"simulation_seconds_per_sample":DT,
        "telemetry_sha256":hashlib.sha256((work/"telemetry.npz").read_bytes()).hexdigest()}
    for group,subset in table.groupby("split"):
        summary["sample_counts"][group]=np.bincount(np.concatenate([arrays["y"][slice_run(r)] for r in subset.itertuples()]),minlength=4).tolist()
    dump(reports/"metrics.json",summary)
    if not smoke:
        from .report import render
        render(work,reports,table,arrays,bundle,summary,outcomes,row)
    print(f"{selection['selected']} test Macro F1 {result[selection['selected']]['macro_f1']:.4f}; "
          f"replay {replay['end_to_end_ms_per_sample']:.2f} ms/sample",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--work",type=Path,default=ROOT/"main")
    parser.add_argument("--final",type=Path,default=FINAL)
    parser.add_argument("--reports",type=Path,default=REPORTS)
    a=parser.parse_args()
    with threadpool_limits(limits=2):
        run(a.work,a.final,a.reports)
