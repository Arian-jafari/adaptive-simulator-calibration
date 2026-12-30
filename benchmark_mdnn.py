"""Run each size in a fresh process to isolate peak RSS."""
import sys
import csv
import numpy as np
from lv_mdnn import subset,pairs,SPLITS
from train_mdnn import ROOT, fit, DEV, PAPER,dump

if __name__=="__main__":
    label = sys.argv[1]
    cfg = {"dev":DEV,"paper":PAPER}[label]
    data = [pairs(subset("OK",SPLITS[s])) for s in ("train","val")]
    path=ROOT/"benchmarks"/label
    _,meta=fit(*data,4,11,True,path,dict(cfg,epochs=15,patience=0))
    with path.with_suffix(".csv").open() as f:
        times=np.array([float(row["seconds"]) for row in csv.DictReader(f)])
    record=dict(label=label,params=meta["params"],peak_mib=meta["peak_mib"],
                mean_s=times.mean(),sd_s=times.std(ddof=1),per_1000_s=times.mean()*1000,
                fifty_hours=times.mean()*50000/3600)
    dump(ROOT/f"benchmarks/{label}-timing.json",record)
    print(record)
