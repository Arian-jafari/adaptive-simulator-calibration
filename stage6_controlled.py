"""Controlled top-k and weighted sampling ablation on Stage 4 histories."""
import argparse, csv, json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
import numpy as np
from geometry_ablation import histories, tag, history_files, gaussian
from weighted_sampling import weights_for_ess, MASTER, SOURCE, COUNT
from kan_model import Settings, fit, predict, torch
from joint_sampling import GLOBAL, POOL, rng, uniform
from run_joint_recovery import collect, scaler
from lv_dataset import load, write_csv
from lotka_volterra import RATES

ROOT=Path('results/stage6-controlled-ablation')
NAMES=('KAN top5%','KAN top1% w/rep','KAN Weighted1','MLP top1% w/rep','MLP Weighted1','KAN Gaussian top1%','KAN Weighted1 no-rep')

def worker(job):
    source,out,h,cfg,scale,ref=job; path=out/'batches'/(tag(h)+'.npz')
    if path.exists(): return tag(h),'cached'
    start=perf_counter(); r,s,end,origin=h; key=(MASTER,r,s,end,{'Shared':0,'KAN':1,'MLP':2}[origin])
    bs=[load(p) for p in history_files(source,h)]; z=np.vstack([b['z'] for b in bs]); d=np.concatenate([b['d'] for b in bs]); ok=np.isfinite(d)
    pool=uniform(GLOBAL,POOL,rng(key,2)); fs=int(rng(key,1).integers(2**31)); models=[]; preds=[]; fit_s=[]; score_s=[]
    for kind in ('KAN','MLP'):
        m,mu,sd,meta=fit(kind,z[ok],d[ok],fs,cfg); models.append((m,mu,sd)); fit_s.append(meta['training_s']); t=perf_counter(); preds.append(predict(m,mu,sd,pool)); score_s.append(perf_counter()-t)
    designs=[]; diagnostics=[]
    for j,(kind,top,weighted,replace) in enumerate([('KAN',.05,False,False),('KAN',.01,False,True),('KAN',.01,True,True),('MLP',.01,False,True),('MLP',.01,True,True),('KAN',.01,'gauss',True),('KAN',.01,True,False)]):
        pi=0 if kind=='KAN' else 1; pred=preds[pi]; ix=np.argsort(pred)[:int(POOL*top)]; beta=ess=np.nan
        if weighted in (True,False) and weighted:
            beta,w,ess=weights_for_ess(pred,200); picks=rng(key,40+j).choice(POOL,COUNT,replace=replace,p=w)
        elif weighted=='gauss':
            pts,cov,generated=gaussian(pool[ix],rng(key,40+j)); designs.append(pts); diagnostics.append((np.nan,np.nan,len(np.unique(pts,axis=0)),np.nan)); continue
        else: picks=rng(key,40+j).choice(ix,COUNT,replace=replace)
        designs.append(pool[picks]); diagnostics.append((beta,ess,len(np.unique(picks)),np.nan))
    results=[]; sim=[]
    for j,p in enumerate(designs):
        t=perf_counter(); results.append(collect(p,key,60+j,ref,scale)); sim.append(perf_counter()-t)
    data={k:np.stack([x[k] for x in results]) for k in results[0]}
    tmp=path.with_suffix('.tmp.npz'); np.savez_compressed(tmp,**data,z_history=z,d_history=d,valid_history=ok,predictions=preds,pool=pool,fit_s=fit_s,score_s=score_s,sim_s=sim,diag=diagnostics,key=key,fit_seed=fs); tmp.replace(path)
    return tag(h),round(perf_counter()-start,1)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output',type=Path,default=ROOT); ap.add_argument('--workers',type=int,default=7); ap.add_argument('--smoke',action='store_true'); a=ap.parse_args()
    cfg=json.loads((SOURCE/'config.json').read_text()); st=Settings(**cfg['settings']); center,scale=scaler(); refs=[load(p)['summaries'] for p in sorted(SOURCE.glob('observation-*.npz')) if load(p)['success']]
    hs=list(histories()); hs=hs[:1] if a.smoke else hs; a.output.mkdir(parents=True,exist_ok=True); (a.output/'batches').mkdir(exist_ok=True)
    (a.output/'config.json').write_text(json.dumps(dict(histories=len(hs),strategies=NAMES,master=MASTER,settings=cfg['settings']),indent=2))
    start=perf_counter()
    with ProcessPoolExecutor(a.workers) as ex:
        for i,f in enumerate(as_completed([ex.submit(worker,(SOURCE,a.output,h,st,scale,refs[h[0]])) for h in hs]),1): print(i,len(hs),*f.result(),flush=True)
    (a.output/'elapsed.json').write_text(json.dumps(dict(wall_s=perf_counter()-start,workers=a.workers)))
    if not a.smoke: analyze(a.output)

def analyze(root):
    rows=[]
    for h in histories():
        r,s,e,o=h; a=load(root/'batches'/(tag(h)+'.npz')); old=np.sort(a['d_history'][a['valid_history']])
        for i,name in enumerate(NAMES):
            z,d,ok=a['z'][i],a['d'][i],a['success'][i]; order=np.argsort(np.where(ok,d,np.inf)); err=np.linalg.norm(z-np.log(RATES),axis=1)
            rows.append(dict(ref=r,seed=s,round=e,origin=o,strategy=name,mean=np.nanmean(d),best=np.nanmin(d),top10=np.sort(d[ok])[:10].mean(),mean_error=err[ok].mean(),best_error=err[order[0]],failure=1-ok.mean(),duplicate=1-len(np.unique(z,axis=0))/COUNT,improve_best=(ok&(d<old[0])).mean(),seconds=float(np.mean(a['sim_s'])+np.mean(a['fit_s'])+np.mean(a['score_s']))))
    write_csv(root/'runs.csv',rows)
    summ=[]
    for n in NAMES:
        q=[x for x in rows if x['strategy']==n]; summ.append(dict(strategy=n,**{k:np.mean([x[k] for x in q]) for k in ('mean','best','top10','mean_error','best_error','failure','duplicate','improve_best','seconds')}))
    write_csv(root/'summary.csv',summ)
    pairs=[]
    for b in NAMES[1:]:
        x=[v for v in rows if v['strategy']=='KAN Weighted1']; y=[v for v in rows if v['strategy']==b]
        for metric in ('mean','top10','mean_error','best_error','failure','duplicate','improve_best'):
            g=np.array([np.mean([u[metric]-v[metric] for u,v in zip(x,y) if u['ref']==r]) for r in range(5)]); pairs.append(dict(baseline=b,metric=metric,difference=g.mean(),ci_low=g.mean()-2.776*g.std(ddof=1)/np.sqrt(5),ci_high=g.mean()+2.776*g.std(ddof=1)/np.sqrt(5)))
    write_csv(root/'paired.csv',pairs)
    (root/'REPORT.md').write_text('# Stage 6 controlled ablation\n\nSee `summary.csv` and reference paired differences in `paired.csv`. Stage 4/5 definitions are reused: discrepancy is valid-only; best and top-10 are valid outcomes; parameter error is Euclidean distance in log rates for valid attempts and the lowest-discrepancy valid attempt; failure/improvement use all 100 attempts.\n')

if __name__=='__main__': main()
