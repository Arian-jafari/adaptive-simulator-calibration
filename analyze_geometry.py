"""Audit fresh outcomes and summarize paired geometry ablations by reference."""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr, t
from geometry_ablation import ROOT, METHODS, COUNT, histories, tag, history_files
from joint_sampling import GLOBAL, rng, uniform, POOL
from run_joint_recovery import transform
from lotka_volterra import RATES
from lv_dataset import load, write_csv

PAIRS = list(combinations(range(4), 2))
METRICS = ("mean", "median", "best", "top10", "failure", "improve_best",
           "improve_top10", "error", "mean_error", "joint", "successful_joint", "seconds")


def dependence(z):
    pearson = np.corrcoef(z.T)
    spearman = np.corrcoef(rankdata(z, axis=0).T)
    return pearson, spearman, np.cov(z.T)


def geometry_row(identity, name, z):
    p, s, c = dependence(z)
    row = dict(**identity, strategy=name, n=len(z),
               pearson_abs=np.mean(abs(p[np.triu_indices(4,1)])),
               spearman_abs=np.mean(abs(s[np.triu_indices(4,1)])),
               spread=np.sqrt(np.trace(c)))
    for i in range(4):
        row[f"mean_z{i+1}"] = z[:,i].mean()
        row[f"sd_z{i+1}"] = z[:,i].std(ddof=1)
    for i,j in PAIRS:
        row[f"pearson_{i+1}{j+1}"] = p[i,j]
        row[f"spearman_{i+1}{j+1}"] = s[i,j]
        row[f"cov_{i+1}{j+1}"] = c[i,j]
    for i in range(4):
        row[f"cov_{i+1}{i+1}"] = c[i,i]
    return row


def verify_paths(paths):
    x = paths.astype(float)
    means = x.mean(axis=1)
    centered = x-means[:,None,:]
    energy = (centered**2).sum(axis=1)
    return np.column_stack([means,np.log(energy/151),
        *[(centered[:,k:]*centered[:,:-k]).sum(axis=1)/energy for k in (1,2)],
        (centered[:,:,0]*centered[:,:,1]).sum(axis=1)/np.sqrt(energy.prod(axis=1))])


def evaluate(root):
    cfg = json.loads((root/"config.json").read_text())
    for file,digest in cfg["manifest"].items():
        assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==digest, file
    source = Path(cfg["source"])
    scale = load(root/"scaler.npz")["scale"]
    refs = [load(p)["summaries"] for p in sorted(source.glob("observation-*.npz"))
            if load(p)["success"]]
    jobs = list(histories())[:cfg["histories"]]
    rows, geometry, comparisons = [], [], []
    for h in jobs:
        r,s,end,origin = h
        identity = dict(ref=r,seed=s,round=end,origin=origin)
        a = load(root/"batches"/(tag(h)+".npz"))
        assert a["z"].shape==(5,COUNT,4)
        assert np.array_equal(a["success"],np.isfinite(a["d"]))
        np.testing.assert_equal(a["success"],a["failure"]=="")
        np.testing.assert_equal(np.sort(a["region"],axis=0),np.sort(a["independent"],axis=0))
        key = tuple(a["key"])
        assert key==(cfg["master"],r,s,end,{"Shared":0,"KAN":1,"MLP":2}[origin])
        pool = set(map(tuple,uniform(GLOBAL,POOL,rng(key,2))))
        for k in ("region","mlp_region"):
            assert len(a[k])==1000 and set(map(tuple,a[k]))<=pool
        for i,k in [(0,"region"),(1,"independent"),(4,"mlp_region")]:
            np.testing.assert_equal(a["z"][i],a[k][a["indices"]])
        lo,hi = np.quantile(a["region"],[.025,.975],axis=0)
        np.testing.assert_equal(a["rectangle_lo"],lo)
        np.testing.assert_equal(a["rectangle_hi"],hi)
        np.testing.assert_allclose(a["rectangle_volume"],np.prod(hi-lo))
        assert ((a["z"][2]>=lo)&(a["z"][2]<=hi)).all()
        assert ((a["z"]>=-6)&(a["z"]<=4)).all()
        history = np.concatenate([load(p)["d"] for p in history_files(source,h)])
        old = np.sort(history[np.isfinite(history)])
        np.testing.assert_equal(a["previous_best"],old[0])
        np.testing.assert_allclose(a["previous_top10"],old[:10].mean())
        for name,k in [("Selected KAN","region"),("Permuted pool","independent"),
                       ("Selected MLP","mlp_region")]:
            geometry.append(geometry_row(identity,name,a[k]))
        for i,name in enumerate(METHODS):
            z, d, ok = a["z"][i],a["d"][i],a["success"][i]
            good = np.sort(d[ok])
            np.testing.assert_allclose(verify_paths(a["paths"][i,ok]),a["summaries"][i,ok],atol=1e-10)
            np.testing.assert_allclose(np.linalg.norm((transform(a["summaries"][i,ok])-
                        transform(refs[r]))/scale,axis=1),d[ok],atol=1e-10)
            assert len(good)>=10, (h,name,len(good))
            distance = np.linalg.norm(z-np.log(RATES),axis=1)
            joint = (z[:,0]<-3)&(z[:,1]>-1.5)
            model_idx=int(i==4)
            rows.append(dict(**identity, strategy=name, n=COUNT, successes=int(ok.sum()),
                mean=good.mean(),median=np.median(good),best=good[0],top10=good[:10].mean(),
                failure=1-ok.mean(),improve_best=(ok&(d<old[0])).mean(),
                improve_top10=(ok&(d<old[:10].mean())).mean(),
                error=distance[np.nanargmin(d)],mean_error=distance[ok].mean(),
                joint=joint.mean(),successful_joint=(joint&ok).mean(),
                seconds=float(a["fit_s"][model_idx]+a["score_s"][model_idx]+
                              a["design_s"][i]+a["sim_s"][i]),
                fit_s=float(a["fit_s"][model_idx]),sim_s=float(a["sim_s"][i]),
                predicted_mean=np.expm1(a["predictions"][i]).mean(),
                within_predicted_region=float((a["predictions"][i]<=a["region_scores"][0 if i<4 else 1,-1]).mean()),
                rectangle_volume=float(a["rectangle_volume"]),
                region_score_threshold=float(a["region_scores"][0,-1]),
                event_limit=int((a["failure"][i]=="event_limit").sum()),
                undefined_summary=int((a["failure"][i]=="undefined_summary").sum())))
            geometry.append(geometry_row(identity,name,z))
    summary, ref_rows, paired, per_ref = [], [], [], []
    for name in METHODS:
        subset = [a for a in rows if a["strategy"]==name]
        summary.append(dict(strategy=name,**{f"{k}_mean":np.mean([a[k] for a in subset])
                     for k in METRICS},**{f"{k}_ref_sd":np.std([
                     np.mean([a[k] for a in subset if a["ref"]==r])
                     for r in sorted(set(a["ref"] for a in subset))],ddof=1) for k in METRICS}))
        for r in sorted(set(a["ref"] for a in subset)):
            ref_rows.append(dict(strategy=name,ref=r,**{k:np.mean([a[k] for a in subset if a["ref"]==r])
                             for k in METRICS}))
    for name in METHODS[1:]:
        a = [r for r in rows if r["strategy"]==METHODS[0]]
        b = [r for r in rows if r["strategy"]==name]
        assert [(v["ref"],v["seed"],v["round"],v["origin"]) for v in a]==[
                   (v["ref"],v["seed"],v["round"],v["origin"]) for v in b]
        for k in METRICS:
            diff = np.array([x[k]-y[k] for x,y in zip(a,b)])
            refs = sorted(set(x["ref"] for x in a))
            ref_gap = np.array([diff[[x["ref"]==r for x in a]].mean() for r in refs])
            g = ref_gap.mean()
            sd = ref_gap.std(ddof=1) if len(refs)>1 else np.nan
            half = t.ppf(.975,len(refs)-1)*sd/np.sqrt(len(refs)) if len(refs)>1 else np.nan
            favor = 1 if k in ("improve_best","improve_top10","joint","successful_joint") else -1
            base = np.mean([v[k] for v in b])
            paired.append(dict(baseline=name,metric=k,difference=g,ref_sd=sd,
               ci_low=g-half,ci_high=g+half,relative_percent=100*favor*g/base if base else np.nan,
               history_wins=int((favor*diff>0).sum()),history_ties=int((diff==0).sum()),
               histories=len(diff),reference_wins=int((favor*ref_gap>0).sum()),references=len(refs)))
            per_ref.extend(dict(baseline=name,metric=k,ref=r,difference=v) for r,v in zip(refs,ref_gap))
    for k,data in [("runs",rows),("geometry",geometry),("summary",summary),
                   ("references",ref_rows),("paired",paired),("paired_references",per_ref)]:
        write_csv(root/(k+".csv"),data)
    # Relate the change in absolute pair correlation to the change in valid-only discrepancy.
    # These are descriptive associations within references, then averaged across references.
    for name in METHODS[1:]:
        for r in sorted(set(x["ref"] for x in rows)):
            def select(table,strategy):
                return [x for x in table if x["strategy"]==strategy and x["ref"]==r]
            p,q = select(geometry,METHODS[0]),select(geometry,name)
            x,y = select(rows,METHODS[0]),select(rows,name)
            change = np.array([a["pearson_abs"]-b["pearson_abs"] for a,b in zip(p,q)])
            gain = np.array([b["mean"]-a["mean"] for a,b in zip(x,y)])
            rho = spearmanr(change,gain).statistic if len(change)>1 else np.nan
            comparisons.append(dict(baseline=name,ref=r,spearman=rho))
    write_csv(root/"dependence_association.csv",comparisons)
    print("Verified",len(rows),"batches,",len(rows)*COUNT,"attempts")
    for a in summary:
        print(a["strategy"], {k:round(a[k+"_mean"],4) for k in METRICS})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT)
    evaluate(parser.parse_args().output)
