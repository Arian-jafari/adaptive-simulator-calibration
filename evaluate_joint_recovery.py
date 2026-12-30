"""Post-search evaluation. Ground truth is used only here and for reference generation."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from joint_sampling import INITIAL, METHODS, N, GLOBAL, rng, uniform, POOL
from run_joint_recovery import ROOT, transform, scaler
from lotka_volterra import RATES
from lv_dataset import load, write_csv

TRUTH = np.log(RATES)


def crossed(z):
    return (z[:,0]<-3)&(z[:,1]>-1.5)


def read_round(root,r,s,m,j):
    return load(root/f"ref{r}-seed{s}"/f"{'Fixed' if j==1 else m}-{j}.npz")


def rank_corr(x,y):
    good = np.isfinite(y)
    if good.sum()<3 or np.ptp(x[good])==0 or np.ptp(y[good])==0:
        return np.nan
    return spearmanr(x[good],y[good]).statistic


def structure(region):
    # Dependence and curvature in individual projected conditional means.
    # Measure the held-out change in pooled squared error from adding a quadratic.
    a = region[np.random.default_rng(301).permutation(len(region))]
    train,test = a[:700],a[700:]
    errors = []
    for degree in (1,2):
        err = 0.
        for i in range(4):
            for j in range(4):
                if i==j:
                    continue
                coef = np.polyfit(train[:,i],train[:,j],degree)
                err += np.mean((np.polyval(coef,test[:,i])-test[:,j])**2)
        errors.append(err)
    corr = np.corrcoef(region.T)
    return np.max(abs(corr-np.eye(4))), 1-errors[1]/errors[0]


def run_metrics(root,config,r,s,m,ref,scale):
    rows = []
    past = []
    low,high = INITIAL.bounds
    for j in range(1,config["rounds"]+1):
        a = read_round(root,r,s,m,j)
        past.append(a)
        key = (config["master"],r,s,j)
        if m in ("MLP","KAN") and j>1:
            assert a["region"].shape==(1000,4)
            assert len(np.unique(a["z"][:100],axis=0))==100
            region = set(map(tuple,a["region"]))
            assert all(tuple(v) in region for v in a["z"][:100])
            candidates = set(map(tuple,uniform(GLOBAL,POOL,rng(key,5))))
            assert region <= candidates
            assert np.all(np.diff(a["scores"])>=0)
        if m!="Fixed" and j>1:
            np.testing.assert_equal(a["z"][-25:],uniform(GLOBAL,25,rng(key,2)))
        for p,count in [("",N),("eval_",25)]:
            ok = a[p+"success"]
            assert len(ok)==count and np.isfinite(a[p+"d"]).sum()==ok.sum()
            np.testing.assert_equal(ok,a[p+"failure"]=="")
            np.testing.assert_allclose(a[p+"d"],np.linalg.norm(
                (transform(a[p+"summaries"])-transform(ref))/scale,axis=1))
        z = np.vstack([b["z"] for b in past])
        d = np.concatenate([b["d"] for b in past])
        assert ((z>=-6)&(z<=4)).all()
        valid = np.isfinite(d)
        ids = np.argsort(d)[:valid.sum()]
        assert len(ids)>=10
        np.testing.assert_equal(a["eval_z"],np.repeat(z[ids[:5]],5,axis=0))
        elite = ids[:int(np.ceil(.10*len(ids)))]
        best = z[ids[0]]
        delta = abs(best-TRUTH)
        outside = ((z<low)|(z>high)).any(1)
        predictive = a["eval_d"]
        in_joint = crossed(z)
        row = dict(method=m,ref=r,seed=s,round=j,budget=j*N,
                   best=d[ids[0]],top10=d[ids[:10]].mean(),elite_median=np.median(d[elite]),
                   predictive=np.nanmean(predictive) if np.isfinite(predictive).any() else np.nan,
                   predictive_fail=1-a["eval_success"].mean(),predictive_n=a["eval_success"].sum(),
                   error=np.linalg.norm(delta),minimum=np.linalg.norm(z-TRUTH,axis=1).min(),
                   elite_error=np.linalg.norm(z[elite].mean(0)-TRUTH),
                   failures=(~valid).sum(),fail_rate=1-valid.mean(),
                   round_fail=1-a["success"].mean(),outside=outside.mean(),
                   below=(z[:,0]<-3).mean(),above=(z[:,1]>-1.5).mean(),
                   joint=in_joint.mean(),joint_new=crossed(a["z"]).mean(),
                   elite_joint=in_joint[elite].mean(),winner_joint=int(in_joint[ids[0]]),
                   top5_joint=in_joint[ids[:5]].mean(),params=a["params"].item(),
                   train_s=a["training_s"].item(),search_s=sum(float(b["search_s"]) for b in past),
                   total_s=sum(float(b["total_s"]) for b in past),
                   training_s=sum(float(b["training_s"]) for b in past),
                   round_s=float(a["total_s"]),focus_joint=np.nan,region_joint=np.nan,
                   region_corr=np.nan,quadratic_gain=np.nan,rho=np.nan,rho_focus=np.nan,
                   rho_uniform=np.nan,pred_mae=np.nan,focus_d=np.nan,scout_d=np.nan,
                   focus_bias=np.nan)
        if "prediction" in a:
            pred = np.expm1(a["prediction"])
            actual = a["d"]
            row.update(rho=rank_corr(pred,actual),rho_focus=rank_corr(pred[:100],actual[:100]),
                       rho_uniform=rank_corr(pred[100:],actual[100:]),
                       pred_mae=np.nanmean(abs(pred-actual)),
                       focus_d=np.nanmean(actual[:100]),scout_d=np.nanmean(actual[100:]),
                       focus_bias=np.nanmean(pred[:100]-actual[:100]),
                       focus_joint=crossed(a["z"][:100]).mean(),region_joint=crossed(a["region"]).mean())
            row["region_corr"],row["quadratic_gain"]=structure(a["region"])
        for i in range(4):
            row[f"error_z{i+1}"]=delta[i]
            row[f"best_z{i+1}"]=best[i]
        cov = np.cov(z[elite].T)
        for i in range(4):
            for l in range(i,4):
                row[f"cov_{i+1}{l+1}"]=cov[i,l]
        rows.append(row)
    return rows


def aggregate(rows,config):
    grouped,summary,paired = [],[],[]
    for j in range(1,config["rounds"]+1):
        metrics = list(rows[0])[4:]
        means = {}
        for m in METHODS:
            blocks = [[a for a in rows if a["ref"]==r and a["method"]==m and a["round"]==j]
                      for r in range(config["references"])]
            assert all(len(b)==config["seeds"] for b in blocks)
            means[m]={}
            for k in metrics:
                x=np.array([[a[k] for a in b] for b in blocks],float)
                if np.isnan(x).all():
                    continue
                mu=np.nanmean(x,axis=1)
                sd=np.nanstd(x,axis=1,ddof=1) if x.shape[1]>1 else np.full(len(x),np.nan)
                means[m][k]=mu
                for r in range(len(x)):
                    grouped.append(dict(method=m,round=j,metric=k,ref=r,mean=mu[r],seed_sd=sd[r]))
                summary.append(dict(method=m,round=j,metric=k,mean=mu.mean(),
                    ref_sd=mu.std(ddof=1) if len(mu)>1 else np.nan,
                    within_ref_sd=np.sqrt(np.mean(sd**2))))
        for m in METHODS[:-1]:
            for k in ("best","top10","elite_median","predictive","error","joint","fail_rate"):
                gap=means["KAN"][k]-means[m][k]
                paired.append(dict(round=j,baseline=m,metric=k,mean=gap.mean(),
                    ref_sd=gap.std(ddof=1) if len(gap)>1 else np.nan,
                    **{f"ref{i}":v for i,v in enumerate(gap)}))
    return grouped,summary,paired


def evaluate(root):
    config=json.loads((root/"config.json").read_text())
    scale=load(root/"scaler.npz")
    for v,key in zip(scaler(),("center","scale")):
        np.testing.assert_equal(v,scale[key])
    refs=[load(p) for p in sorted(root.glob("observation-*.npz"),key=lambda p:int(p.stem.split("-")[1]))]
    refs=[a["summaries"] for a in refs if a["success"]]
    rows=[]
    for r,ref in enumerate(refs):
        for s in range(config["seeds"]):
            for m in METHODS:
                rows.extend(run_metrics(root,config,r,s,m,ref,scale["scale"]))
    grouped,summary,paired=aggregate(rows,config)
    for key,a in [("runs",rows),("references",grouped),("summary",summary),("paired",paired)]:
        write_csv(root/f"{key}.csv",a)
    print(len(rows),"round records verified")
    for m in METHODS:
        print(m,[(a["metric"],round(a["mean"],4)) for a in summary
                 if a["method"]==m and a["round"]==config["rounds"] and a["metric"] in
                 ("best","top10","predictive","error","joint","fail_rate","total_s")])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT)
    evaluate(parser.parse_args().output)
