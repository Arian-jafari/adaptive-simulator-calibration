"""Summaries of fixed, validation-selected models and paired held-out contrasts."""
import csv
import numpy as np
from mdnn import ROOT
from lv_dataset import BOXES,write_csv

MET = ROOT/"metrics"
REF = ROOT/"reference_observations"
LABEL = {0:"Constant",1:"Single",4:"MDNN"}


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def selected(name,k,key="models"):
    return [r for r in read(MET/f"{key}-{name}.csv") if int(r["k"])==k and r["selected"]=="True"]


def arrays(rows,key,folder=MET):
    out=[]
    for r in rows:
        with np.load(folder/(r["tag"]+".npz")) as f:
            out.append(f[key])
    return np.array(out)


def aggregate(rows,keys):
    out={}
    for key in keys:
        v=[float(r[key]) for r in rows if r[key]!=""]
        out[key]=np.mean(v) if v else ""
        out[key+"_sd"]=np.std(v,ddof=1) if len(v)>1 else ""
    return out


def summarize():
    summary,groups,contrast,diagnostics=[],[],[],[]
    for name in BOXES:
        losses={}
        for k,label in LABEL.items():
            rows=selected(name,k)
            meta=dict(support=name,model=label)
            summary.append(dict(**meta,**aggregate(rows,list(rows[0])[6:])))
            losses[k]=arrays(rows,"nll").mean(0)
            for g in ("early","later","none"):
                sub=[r for r in selected(name,k,"extinction") if r["group"]==g]
                groups.append(dict(**meta,group=g,n=sub[0]["n"],**aggregate(sub,["nll","mae","joint90"])))
            for r in rows:
                with np.load(REF/(r["tag"]+"-predictive.npz")) as d:
                    for i in range(len(d["success"])):
                        diagnostics.append(dict(tag=r["tag"],selected=True,index=i,success=d["success"][i],
                            failure=d["failure"][i],events=d["events"][i],seconds=d["seconds"][i],
                            discrepancy=d["discrepancy"][i]))
        idx=np.random.default_rng(701).integers(len(losses[4]),size=(5000,len(losses[4])))
        for k in (0,1):
            diff=losses[k]-losses[4]
            lo,hi=np.quantile(diff[idx].mean(1),[.025,.975])
            contrast.append(dict(support=name,baseline=LABEL[k],gain=diff.mean(),low=lo,high=hi,
                                 median=np.median(diff),fraction_better=(diff>0).mean()))
    for key,rows in [("summary",summary),("subgroups",groups),("contrasts",contrast),("predictive",diagnostics)]:
        write_csv(MET/(key+".csv"),rows)
    for r in summary:
        print(r["support"],r["model"],*[round(r[k],3) for k in
              ["test","shuffled","coverage90","joint90","outside","ref_distance","ref_out"]])


if __name__=="__main__":
    summarize()
