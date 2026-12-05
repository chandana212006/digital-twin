"""Replay a held-out synthetic run or an external eight-channel CSV."""

import argparse
import json
from pathlib import Path
import time

import pandas as pd
from threadpoolctl import threadpool_limits

from .core import FINAL, REPORTS, ROOT, SENSORS
from .inference import AeroTwin


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=Path,default=FINAL)
    p.add_argument("--work",type=Path,default=ROOT/"main")
    p.add_argument("--csv",type=Path)
    p.add_argument("--save",type=Path)
    a=p.parse_args()
    if a.csv:
        samples=pd.read_csv(a.csv,usecols=list(SENSORS)).to_dict("records")
    else:
        from .train import read,slice_run
        metrics=json.loads((REPORTS/"metrics.json").read_text(encoding="utf-8"))
        table,data=read(a.work)
        id_=metrics["replay"]["engine_id"]
        row=table[table.engine_id==id_].iloc[0]
        samples=[dict(zip(SENSORS,line)) for line in data["x"][slice_run(row)]]
    with threadpool_limits(limits=2):
        twin=AeroTwin.load(a.model)
        start=time.perf_counter()
        result=list(twin.replay(samples))
        elapsed=time.perf_counter()-start
    if a.save:
        with a.save.open("x",encoding="utf-8") as stream:
            for i,row in enumerate(result):
                stream.write(json.dumps({"second":i,**row},allow_nan=False)+"\n")
    print(json.dumps({"rows":len(result),"scored":sum(r["class"] is not None for r in result),
          "alarmed_rows":sum(r["alarm"] is True for r in result),
          "end_to_end_ms_per_input":1000*elapsed/max(1,len(result))},indent=2))


if __name__=="__main__":
    main()
