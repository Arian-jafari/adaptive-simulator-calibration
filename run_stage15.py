"""Held-out LV test of one frozen recommendation. Run from kan-recovery."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='1'
import argparse, csv, hashlib, json, time, multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.stats import t
import lotka_volterra as lv

ROOT=Path('results')
A=ROOT/'stage8-generalization'
B=ROOT/'stage9-gp'
METHODS=['GP-Weighted1','KAN-Weighted1','EDGE-Corrected','GP-LCB','Global','Oracle']
TEST=[(25,100),(100,100),(50,50),(50,200),(100,200),(25,50),(80,60),(30,150)]

def select(path):
    with np.load(path,allow_pickle=False) as f:
        z=f['z'].astype(float)
        d=f['d'].astype(float).reshape(-1)
    if z.shape!=(50,4) or d.size!=50 or not np.isfinite(z).all() or (d<0).any():
        raise ValueError(f'Unexpected validation records in {path}')
    unique,idx,n=np.unique(z,axis=0,return_inverse=True,return_counts=True)
    if len(n)!=5 or not np.all(n==10):
        raise ValueError(f'Expected five settings with ten reruns each in {path}')
    loss=np.ones(50)
    ok=np.isfinite(d)
    loss[ok]=d[ok]/(1+d[ok])
    scores=np.bincount(idx.reshape(-1),weights=loss)/10
    i=scores.argmin()
    return unique[i].tolist(),float(scores[i])

def simulate(z,xy,n,key):
    # Bounded population transform. A failed run is a separate outcome.
    rng=np.random.default_rng(key)
    out=np.zeros((n,303))
    extinct=0
    for i in range(n):
        try:
            a=lv.simulate(rng,log_rates=z,initial=xy)
        except RuntimeError as err:
            if str(err).lower() not in ('event limit reached','nonfinite event rate'):
                raise
            out[i,-1]=2
            continue
        a=np.asarray(a,float)
        if a.shape!=(151,2) or not np.array_equal(a[0],xy):
            raise ValueError('Check LV simulator time grid and initial condition')
        if not np.isfinite(a).all() or np.any(a<0):
            raise ValueError('Invalid LV path')
        out[i,:-1]=(a/(100+a)).ravel()/np.sqrt(302)
        extinct+=int((a==0).any())
    fail=int(np.sum(out[:,-1]>0))
    return out,fail/n,extinct/(n-fail) if fail<n else None

def energy(x,y):
    # U-statistic can be slightly negative. Do not truncate.
    return float(2*cdist(x,y).mean()-pdist(x).mean()-pdist(y).mean())

def worker(job):
    j,c,r,s,b,h,truth,choices,n,folder=job
    path=folder/f'job-{j:04d}.json'
    if path.exists():
        return json.loads(path.read_text())
    xy=TEST[h]
    # Share target paths across methods, boxes and seeds for a given reference.
    x,xf,xe=simulate(truth,xy,n,[151501,c,r,h])
    rows=[]
    for i,(m,(z,val)) in enumerate(zip(METHODS,choices)):
        y,yf,ye=simulate(z,xy,n,[151502,j,i])
        rows.append(dict(case=c,reference=r,seed=s,box=b,x=xy[0],y=xy[1],method=m,
                         energy=energy(x,y),failure=yf,target_failure=xf,
                         extinction_successful=ye,target_extinction_successful=xe,
                         validation_loss=val,log_rates=z))
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(rows,allow_nan=False))
    tmp.replace(path)
    return rows

def save(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def summarize(rows,folder):
    rows.sort(key=lambda x:tuple(x[k] for k in ('case','reference','box','seed','x','y','method')))
    save(folder/'details.csv',rows)
    summary=[]
    paired=[]
    for b in ['pooled','original','inside','mild']:
        q=[x for x in rows if b=='pooled' or x['box']==b]
        if not q: continue
        refs=sorted(set((x['case'],x['reference']) for x in q))
        means={}
        for m in METHODS:
            v=[x for x in q if x['method']==m]
            means[m]=np.array([np.mean([x['energy'] for x in v if (x['case'],x['reference'])==k]) for k in refs])
            summary.append(dict(box=b,method=m,energy=means[m].mean(),
                 failure=np.mean([x['failure'] for x in v]),target_failure=np.mean([x['target_failure'] for x in v]),references=len(refs)))
        if len(refs)>1:
            for a in METHODS[:2]:
                for other in ['EDGE-Corrected','GP-LCB','Global']:
                    d=means[a]-means[other]
                    half=t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
                    paired.append(dict(box=b,method=a,baseline=other,difference=d.mean(),
                         low=d.mean()-half,high=d.mean()+half,wins=int((d<0).sum()),references=len(d)))
    save(folder/'summary.csv',summary)
    if paired: save(folder/'paired.csv',paired)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--check',action='store_true')
    p.add_argument('--original-only',action='store_true')
    args=p.parse_args()
    cfg=json.loads((A/'config.json').read_text())
    if [cfg[k] for k in ['references_per_case','seeds','rounds']]!=[3,2,5] or len(cfg['rates'])!=3:
        raise ValueError('Expected full Stage 8 design')
    folder=ROOT/('stage15-smoke' if args.smoke else 'stage15-original' if args.original_only else 'stage15-heldout')
    n=4 if args.smoke else 100
    jobs=[]
    for c,r,s in np.ndindex(3,3,2):
        truth=np.log(cfg['rates'][c]).tolist()
        for b in ['original','inside','mild']:
            if args.original_only and b!='original': continue
            rel=Path(f'case-{c+1}')/b/f'ref{r}-seed{s}'
            paths=[(B if m.startswith('GP-') else A)/rel/m/'predictive.npz' for m in METHODS[:-1]]
            choices=[select(f) for f in paths]+[(truth,None)]
            for h in range(len(TEST)):
                jobs.append((len(jobs),c+1,r,s,b,h,truth,choices,n,folder))
    if args.smoke: jobs=jobs[:2]
    print(f'Validated inputs. {len(jobs)} jobs, up to {len(jobs)*7*n:,} simulator calls including targets.',flush=True)
    if args.check: return
    folder.mkdir(exist_ok=True)
    hashfile=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
    config=dict(script=hashfile(__file__),simulator=hashfile(lv.__file__),jobs=[j[:-1] for j in jobs])
    manifest=folder/'manifest.json'
    data=json.dumps(config,sort_keys=True)
    if manifest.exists() and manifest.read_text()!=data:
        raise RuntimeError('Changed inputs or code. Move the old output folder before a new run.')
    manifest.write_text(data)
    start=time.monotonic()
    rows=[]
    with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        fs=[pool.submit(worker,j) for j in jobs]
        try:
            for i,f in enumerate(as_completed(fs),1):
                rows.extend(f.result())
                print(f'[{i}/{len(jobs)}] elapsed {(time.monotonic()-start)/60:.1f} min',flush=True)
        except BaseException:
            for f in fs: f.cancel()
            raise
    summarize(rows,folder)
    print(folder)
    print((folder/'summary.csv').read_text())
if __name__=='__main__': main()
