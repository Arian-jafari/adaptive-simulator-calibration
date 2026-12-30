"""Verify Stage 5 batches and produce metric and paired CSV files."""
import argparse, csv, json
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.stats import t
from geometry_ablation import histories, tag, METHODS
from run_joint_recovery import transform
from lotka_volterra import RATES
from lv_dataset import load, write_csv
from weighted_sampling import ROOT, SOURCE, TARGETS, COUNT

def rows_for(root):
    cfg=json.loads((root/"config.json").read_text()); source=Path(cfg["source"])
    scale=load(root/"scaler.npz")["scale"]
    refs=[load(p)["summaries"] for p in sorted(source.glob("observation-*.npz")) if load(p)["success"]]
    out=[]
    for h in list(histories())[:cfg["histories"]]:
        r,s,end,origin=h; a=load(root/"batches"/(tag(h)+".npz")); assert a["z"].shape==(3,COUNT,4)
        key=tuple(a["key"]); assert key==(cfg["master"],r,s,end,{"Shared":0,"KAN":1,"MLP":2}[origin])
        for i,(name,target) in enumerate(TARGETS):
            ok=a["success"][i]; d=a["d"][i]; good=np.sort(d[ok]); assert len(good)>=10
            np.testing.assert_allclose(np.linalg.norm((transform(a["summaries"][i,ok])-transform(refs[r]))/scale,axis=1),d[ok],atol=1e-10)
            distance=np.linalg.norm(a["z"][i]-np.log(RATES),axis=1); old=np.sort(a["d_history"][a["valid_history"]])
            out.append(dict(ref=r,seed=s,round=end,origin=origin,strategy=name,n=COUNT,successes=int(ok.sum()),
                mean=good.mean(),median=np.median(good),best=good[0],top10=good[:10].mean(),failure=1-ok.mean(),
                improve_best=(ok&(d<old[0])).mean(),improve_top10=(ok&(d<old[:10].mean())).mean(),
                error=distance[np.nanargmin(d)],mean_error=distance[ok].mean(),
                joint=((a["z"][i,:,0]<-3)&(a["z"][i,:,1]>-1.5)).mean(),
                successful_joint=(((a["z"][i,:,0]<-3)&(a["z"][i,:,1]>-1.5))&ok).mean(),
                seconds=float(a["fit_s"]+a["score_s"]+a["sim_s"][i]),fit_s=float(a["fit_s"]),sim_s=float(a["sim_s"][i]),
                beta=float(a["beta"][i]),achieved_ess=float(a["achieved_ess"][i]),unique=int(a["unique"][i]),
                duplicate_rate=1-int(a["unique"][i])/COUNT,max_probability=float(a["max_probability"][i]),
                event_limit=int((a["failure"][i]=="event_limit").sum())))
    return out

def read_stage4():
    with (Path("results/stage4-geometry-ablation")/"runs.csv").open() as f: return list(csv.DictReader(f))

def main(root):
    rows=rows_for(root); write_csv(root/"runs.csv",rows)
    keys=("mean","median","best","top10","failure","improve_best","improve_top10","error","mean_error","joint","successful_joint","seconds","beta","achieved_ess","unique","duplicate_rate","max_probability")
    summary=[]; refs=[]
    for name,_ in TARGETS:
        q=[x for x in rows if x["strategy"]==name]
        summary.append(dict(strategy=name,**{k+"_mean":float(np.mean([x[k] for x in q])) for k in keys},**{k+"_ref_sd":float(np.std([np.mean([x[k] for x in q if x["ref"]==r]) for r in range(5)],ddof=1)) for k in keys}))
        for r in range(5): refs.append(dict(strategy=name,ref=r,**{k:float(np.mean([x[k] for x in q if x["ref"]==r])) for k in keys}))
    write_csv(root/"summary.csv",summary); write_csv(root/"references.csv",refs)
    base=read_stage4(); base={(int(x["ref"]),int(x["seed"]),int(x["round"]),x["origin"],x["strategy"]):x for x in base}
    paired=[]; per=[]
    for weighted in [x[0] for x in TARGETS]:
      for name in ("KAN Joint","KAN Gaussian"):
        subset=[x for x in rows if x["strategy"]==weighted]
        for metric in ("mean","median","best","top10","failure","improve_best","improve_top10","error","mean_error","joint","successful_joint"):
            dif=[]
            for x in subset:
                b=base[(x["ref"],x["seed"],x["round"],x["origin"],name)]
                dif.append((x[metric] if isinstance(x[metric],float) else float(x[metric]))-float(b[metric]))
            refgap=np.array([np.mean([dif[i] for i,x in enumerate(subset) if x["ref"]==r]) for r in range(5)]); g=refgap.mean(); sd=refgap.std(ddof=1); half=t.ppf(.975,4)*sd/np.sqrt(5)
            favor=1 if metric in ("improve_best","improve_top10","joint","successful_joint") else -1
            paired.append(dict(strategy=weighted,baseline=name,metric=metric,difference=g,ci_low=g-half,ci_high=g+half,relative_percent=100*favor*g/np.mean([float(base[(x["ref"],x["seed"],x["round"],x["origin"],name)][metric]) for x in subset]),history_wins=int((favor*np.array(dif)>0).sum()),reference_wins=int((favor*refgap>0).sum()),histories=len(dif),references=5))
            per.extend(dict(strategy=weighted,baseline=name,metric=metric,ref=r,difference=v) for r,v in enumerate(refgap))
    write_csv(root/"paired.csv",paired); write_csv(root/"paired_references.csv",per)
    report=["# Stage 5 · Adaptive weighted KAN sampling\n",f"Evaluated {len(rows)} weighted history-strategy batches ({len(rows)*COUNT} attempts). Weights use stable softmax of the KAN's original-scale log1p discrepancy prediction.\n","\n| Strategy | Mean | Top10 | Failure % | Beat prior best % | Beta | ESS | Unique | Duplicate % | Max p |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for x in summary: report.append(f"| {x['strategy']} | {x['mean_mean']:.4f} | {x['top10_mean']:.4f} | {100*x['failure_mean']:.2f} | {100*x['improve_best_mean']:.2f} | {x['beta_mean']:.5g} | {x['achieved_ess_mean']:.2f} | {x['unique_mean']:.2f} | {100*x['duplicate_rate_mean']:.2f} | {x['max_probability_mean']:.5f} |")
    report += ["\nPaired estimates are in `paired.csv`, using Stage 4 KAN Joint and KAN Gaussian on the same frozen histories. Confidence intervals are 95% paired t intervals across five reference means.\n"]
    (root/"REPORT.md").write_text("\n".join(report)); print("Verified",len(rows),"weighted batches")
    for x in summary: print(x["strategy"],round(x["mean_mean"],4),round(x["achieved_ess_mean"],2))

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--output",type=Path,default=ROOT); main(p.parse_args().output)
