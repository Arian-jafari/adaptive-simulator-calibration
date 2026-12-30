"""Protocol B inspection, fixed seed splits and validation-only model selection."""
import argparse
import json
import numpy as np
from mdnn import torch
import lv_dataset as ds
from lotka_volterra import FEATURES
from mdnn import ROOT
from train_mdnn import fit, DEV, SEEDS, dump, write_csv

EXPECTED = dict(zip(ds.BOXES,[1233,1249,1121,1066,943]))
SPLITS = dict(train=list(range(6)),val=[6,7],test=[8,9])


def subset(name,seeds):
    chunks = []
    for seed in seeds:
        d = ds.load(ds.ROOT/"datasets"/f"{name}-{seed}.npz")
        valid = d["B"] & d["success"]
        p = d["paths"][valid]
        group = np.where(p[:,1,1]==0,"early",np.where(p[:,-1,1]==0,"later","none"))
        chunks.append(dict(x=d["summaries"][valid], z=d["z"][valid],
                           uid=d["attempt_id"][valid], group=group, seed=d["master_seed"][valid]))
    return {key:np.concatenate([c[key] for c in chunks]) for key in chunks[0]}


def pairs(d):
    return tuple(torch.tensor(d[k],dtype=torch.float32) for k in ("x","z"))


def inspect():
    summary,features,groups = [],[],[]
    for name in ds.BOXES:
        d = subset(name,range(10))
        x = d["x"]
        assert len(x)==EXPECTED[name] and len(set(d["uid"]))==len(x)
        assert np.isfinite(x).all()
        corr = np.corrcoef(x.T)
        np.savetxt(ROOT/f"metrics/corr-{name}.csv",corr,delimiter=",",header=",".join(FEATURES),comments="")
        i,j = np.unravel_index(np.argmax(np.triu(abs(corr),1)),corr.shape)
        row = dict(support=name,n=len(x),duplicates=len(x)-len(np.unique(x,axis=0)),
                   early=int((d["group"]=="early").sum()),strongest=FEATURES[i]+" / "+FEATURES[j],
                   correlation=corr[i,j])
        for key,seeds in SPLITS.items():
            mask = np.isin(d["seed"],seeds)
            row[key] = int(mask.sum())
            groups.append(dict(support=name,split=key,**{g:int((mask&(d["group"]==g)).sum())
                                                        for g in ("early","later","none")}))
        print(row)
        summary.append(row)
        for f,v in zip(FEATURES,x.T):
            _,counts = np.unique(v,return_counts=True)
            features.append(dict(support=name,feature=f,min=v.min(),median=np.median(v),
                                 max=v.max(),sd=v.std(),unique=len(counts),modal_fraction=counts.max()/len(v),
                                 iqr=np.quantile(v,.75)-np.quantile(v,.25)))
    assert sum(r["early"] for r in summary)==4231
    for key,rows in [("inspection",summary),("features",features),("groups",groups)]:
        write_csv(ROOT/f"metrics/{key}.csv",rows)
    dump(ROOT/"configs/run.json",dict(development=DEV,splits=SPLITS,initializations=SEEDS,
         preprocessing=["standard","log1p_means"],selection="minimum mean validation NLL per support and k",
         activation="SiLU",optimizer="Adam",torch=str(torch.__version__),numpy=np.__version__,
         synthetic_sizes=[3072,512,768],draws=1024,reference_seed=20261222))


def choices(name):
    return json.loads((ROOT/f"configs/{name}.json").read_text())


def train(name):
    tr,va = [pairs(subset(name,SPLITS[key])) for key in ("train","val")]
    records,chosen = [],{}
    for k in (1,4):
        candidates = {}
        for transform in ("standard","log1p"):
            vals = []
            for seed in SEEDS:
                tag = f"{name}-{k}-{transform}-{seed}"
                model,meta = fit(tr,va,k,seed,transform=="log1p",ROOT/"checkpoints"/tag)
                dump(ROOT/f"preprocessing/{tag}.json",dict(log1p=transform=="log1p",
                     **{s:getattr(model,s).tolist() for s in ("xm","xs","zm","zs")}))
                vals.append(meta["val"])
                records.append(dict(tag=tag,k=k,transform=transform,seed=seed,
                               **{s:meta[s] for s in ("train","val","best_epoch","epochs","seconds")}))
                print(tag,meta["best_epoch"],meta["val"],flush=True)
            candidates[transform] = float(np.mean(vals))
        chosen[str(k)] = dict(validation=candidates,selected=min(candidates,key=candidates.get))
    write_csv(ROOT/f"metrics/candidates-{name}.csv",records)
    dump(ROOT/f"configs/{name}.json",chosen)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["inspect","smoke","train"])
    parser.add_argument("supports",nargs="*")
    args=parser.parse_args()
    if args.action=="inspect":
        inspect()
    elif args.action=="smoke":
        data = [pairs(subset("OK",SPLITS[s])) for s in ("train","val")]
        model,meta = fit(*data,4,11,True,ROOT/"checkpoints/smoke",dict(DEV,epochs=5))
        print(meta)
        assert np.isfinite(meta["val"])
    else:
        for support in args.supports or ds.BOXES:
            train(support)
