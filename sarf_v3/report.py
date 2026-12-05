"""Publication figures and evidence-backed paper from completed V3 results."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .core import CLASSES, DT, HISTORY, SENSORS, TARGETS, UNITS
from .evaluation import representative
from .features import forecast
from .train import EXPERIMENTS, slice_run

COLORS = ["#244e73","#bb5e32","#287e75","#775a9b"]
SHORT = ("Normal","Thermal","Lubrication","Vibration")


def render(work,dest,table,arrays,bundle,m,outcomes,representative_row):
    fig_dir=dest/"figures"
    fig_dir.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,
                         "grid.alpha":.16,"font.size":10,"figure.dpi":115})
    chosen=m["selected"]
    test=m["test"]
    final=test[chosen]
    records=[]
    for code in EXPERIMENTS:
        r=test[code]
        records.append({"id":code,"model":r["label"],"selected":code==chosen,
           **{k:r[k] for k in ("macro_f1","accuracy","balanced_accuracy","binary_f1","false_starts_per_hour",
                              "normal_alarm_fraction","event_recall","missed_events","median_delay_s","serialized_bytes")},
           "validation_macro_f1":m["validation"][code]["macro_f1"],
           **{f"{s.lower()}_recall":r["classes"][c]["recall"] for s,c in zip(SHORT,CLASSES)}})
    pd.DataFrame(records).to_csv(dest/"model_comparison.csv",index=False)

    def save(fig,name):
        fig.tight_layout()
        fig.savefig(fig_dir/f"{name}.png",dpi=190,bbox_inches="tight")
        plt.close(fig)

    test_runs=table[table.split=="test"]
    for cls in range(4):
        row=representative(test_runs,cls)
        x=arrays["x"][slice_run(row)]
        fig,axes=plt.subplots(4,2,figsize=(10,8),sharex=True)
        for i,ax in enumerate(axes.flat):
            ax.plot(np.arange(len(x)),x[:,i],color=COLORS[cls],lw=1.3)
            ax.set_ylabel(UNITS[i]); ax.set_title(SENSORS[i],loc="left",fontsize=10)
            if cls:
                ax.axvspan(row.onset_s,len(x)-1,color="#f9d8a7",alpha=.48)
        fig.supxlabel("Simulated time (s)")
        fig.suptitle(f"{SHORT[cls]} trajectory · test engine {row.engine_id}")
        save(fig,f"0{cls+1}_{SHORT[cls].lower()}_trajectory")

    normal=representative(test_runs,0)
    x=arrays["x"][slice_run(normal)]
    pred=forecast(x,bundle["reference"],1)
    fig,axes=plt.subplots(3,2,figsize=(10,7),sharex=True)
    for j,i in enumerate(TARGETS):
        ax=axes.flat[j]
        ax.plot(x[:,i],color=COLORS[0],label="Observed",lw=1.4)
        ax.plot(pred[:,j],color=COLORS[1],label="Healthy reference",alpha=.75,lw=1)
        ax.set_title(SENSORS[i],loc="left");ax.set_ylabel(UNITS[i])
    axes.flat[0].legend()
    axes.flat[-1].set_visible(False)
    fig.supxlabel("Simulated time (s)")
    fig.suptitle("One-step healthy reference predictions")
    save(fig,"05_healthy_reference")

    fig,axes=plt.subplots(3,1,figsize=(9,7),sharex=False)
    for cls,(ax,i) in enumerate(zip(axes,(2,4,6)),start=1):
        row=representative(test_runs,cls)
        s=slice_run(row)
        x=arrays["x"][s]; r=x[:,i]-forecast(x,bundle["reference"],1)[:,TARGETS.index(i)]
        ax.plot(r,color=COLORS[cls],label=f"{SENSORS[i]} residual")
        ax.set_ylabel(UNITS[i])
        ax.axvline(row.onset_s,color="#26333a",ls="--",lw=1,label="Recorded onset")
        other=ax.twinx()
        other.plot(arrays["severity"][s],color="#87815b",alpha=.42,label="Injected progression")
        other.set_ylabel("Severity scale")
        ax.legend(loc="upper left")
        other.legend(loc="lower right",fontsize=8)
    axes[-1].set_xlabel("Simulated time (s)")
    fig.suptitle("Subsystem residuals across fault progression")
    save(fig,"06_fault_residuals")

    fig,axes=plt.subplots(1,2,figsize=(10,4))
    orders=[("M1","M2","M3","M4","M5"),("M3","A1","M4","M5")]
    titles=["Standalone and ensemble models","Specialization, residual and alarm ablations"]
    for ax,order,title in zip(axes,orders,titles):
        y=np.arange(len(order))
        ax.bar(y-.16,[m["validation"][k]["macro_f1"] for k in order],.31,color=COLORS[0],label="Validation")
        ax.bar(y+.16,[test[k]["macro_f1"] for k in order],.31,color=COLORS[2],label="Test")
        ax.set(xticks=y,xticklabels=order,ylabel="Macro F1",ylim=(0,1),title=title)
        ax.legend(loc="lower right")
    save(fig,"07_classifier_and_ablation")

    fig,axes=plt.subplots(2,3,figsize=(12,8))
    for ax,code in zip(axes.flat,EXPERIMENTS):
        cm=np.array(test[code]["confusion"])
        row_frac=cm/cm.sum(axis=1,keepdims=True)
        ax.imshow(row_frac,cmap="Blues",vmin=0,vmax=1)
        for i,j in np.ndindex(cm.shape):
            ax.text(j,i,f"{cm[i,j]:,}",ha="center",va="center",fontsize=8,
                    color="white" if row_frac[i,j]>.5 else "#253843")
        ax.set(xticks=range(4),yticks=range(4),xticklabels=SHORT,yticklabels=SHORT,title=code)
        ax.tick_params(axis="x",labelrotation=18)
        ax.grid(False)
    fig.supylabel("Label")
    fig.supxlabel("Predicted")
    fig.suptitle("Test confusion matrices · counts")
    save(fig,"08_confusion_matrices")

    fig,ax=plt.subplots(figsize=(8,4.1))
    for i,key in enumerate(("precision","recall","f1")):
        ax.bar(np.arange(4)+(i-1)*.23,[final["classes"][c][key] for c in CLASSES],.22,
               label=key.capitalize(),color=COLORS[i])
    ax.set(xticks=range(4),xticklabels=SHORT,ylim=(0,1),ylabel="Score",title=f"{chosen} · final test class metrics")
    ax.legend()
    save(fig,"09_per_class_scores")

    fig,ax=plt.subplots(figsize=(8,4.5))
    val=m["alarm_sweep"]
    ax.scatter([r["false_starts_per_hour"] for r in val],[100*r["event_recall"] for r in val],
               color="#7692a2",alpha=.55,label="Validation alarm policies")
    for k,color in zip(("M3","M4","M5",chosen),COLORS):
        r=m["validation"][k]
        ax.scatter(r["false_starts_per_hour"],100*r["event_recall"],s=55,color=color,label=f"{k} validation")
    ax.axvline(5,ls="--",color="#a45625",label="5 starts/h target")
    ax.set(xlabel="False alarm starts / normal simulated hour",ylabel="Detected events (%)",
           title="Validation alarm trade-off",ylim=(0,104))
    ax.legend(fontsize=8)
    save(fig,"10_false_alarms_vs_events")

    fig,axes=plt.subplots(1,2,figsize=(10,4))
    sev=final["severity"]
    names=list(sev)
    x=np.arange(len(names))
    axes[0].bar(x-.16,[sev[k]["binary_recall"] or 0 for k in names],.31,label="Any anomaly",color=COLORS[0])
    axes[0].bar(x+.16,[sev[k]["correct_category_recall"] or 0 for k in names],.31,label="Correct category",color=COLORS[2])
    axes[0].set(xticks=x,xticklabels=names,ylabel="Recall",xlabel="Injected severity scale",ylim=(0,1),
                  title="Sample recall by fault severity")
    axes[0].legend()
    variants=m["scenarios"]
    order=["Test",*variants]
    axes[1].bar(order,[final["macro_f1"],*[r["macro_f1"] for r in variants.values()]],color=COLORS[2])
    axes[1].set(ylabel="Macro F1",ylim=(0,1),title="Independent synthetic perturbations")
    axes[1].tick_params(axis="x",labelrotation=25)
    save(fig,"11_severity_and_robustness")

    fig,axes=plt.subplots(1,2,figsize=(10,4))
    clocks=m["fit_seconds"]
    architectures={"M1":clocks["rf"],"M2":clocks["global"],"M3":clocks["rf"]+clocks["global"],
                   "M4 / M5":clocks["global"]+clocks["specialists"],"A1":sum(m["ablation_fit_seconds"].values())}
    axes[0].bar(list(architectures),list(architectures.values()),color=COLORS[0])
    axes[0].set(ylabel="Fit time (s)",title="Final base fits, excluding shared OOF")
    replay=m["replay"]
    axes[1].bar(["All shared base heads\n(batch)",f"{chosen} package\n(streaming)"],
                [m["base_shared_batch_ms_per_sample"],replay["end_to_end_ms_per_sample"]],color=COLORS[2])
    axes[1].set(ylabel="Time per sample (ms)",title="Inference on the evaluation host")
    save(fig,"12_computational_cost")

    row=representative_row
    x=arrays["x"][slice_run(row)]
    truth=arrays["y"][slice_run(row)]
    fig,axes=plt.subplots(3,1,figsize=(9,7),sharex=True)
    axes[0].plot(x[:,2],label="Observed CHT",color=COLORS[0])
    axes[0].plot([r["healthy_prediction"]["cht_c"] for r in outcomes],label="Healthy CHT estimate",color=COLORS[1])
    axes[0].set_ylabel("CHT (°C)")
    for c in range(4):
        axes[1].plot([r["fused_scores"][CLASSES[c]] if r["fused_scores"] else np.nan for r in outcomes],
                     label=SHORT[c],color=COLORS[c])
    axes[1].set_ylabel("Uncalibrated score")
    axes[2].step(np.arange(len(truth)),truth,where="post",label="Recorded class",color=COLORS[0])
    axes[2].step(np.arange(len(truth)),[r["class"] if r["class"] is not None else np.nan for r in outcomes],
                 where="post",label="Deployed class",color=COLORS[1],ls="--")
    axes[2].set(yticks=range(4),yticklabels=SHORT,xlabel="Simulated time (s)")
    for ax in axes:
        ax.axvline(row.onset_s,ls=":",color="#55656a")
        ax.legend(loc="best",fontsize=8,ncol=2)
    fig.suptitle(f"Portable {chosen} · held-out run {row.engine_id}")
    save(fig,"13_final_replay")
    write_reports(work,dest,m,bundle)


def write_reports(work,dest,m,bundle):
    from .paper import write
    write(work,dest,m,bundle)

