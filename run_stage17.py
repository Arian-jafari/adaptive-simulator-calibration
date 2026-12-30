"""Stage 17: adaptive joint candidate density for simulator calibration.
Run in the existing kan-recovery directory. Reuses Stage 8/9 histories.
Fixed search budget: 125 shared + 4 x 125; 20,000 pool, ESS 200.
No posterior claims. All hyperparameters fixed before running.
"""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[v]='1'
import argparse, csv, hashlib, json, math, time, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from scipy.stats import t
from scipy.spatial.distance import pdist, cdist
import run_stage7 as st
import run_stage9 as gp
import run_stage15 as held

ROOT=Path('results')
SRC=ROOT/'stage8-generalization'
GP=ROOT/'stage9-gp'
BASE=['GP-Weighted1','KAN-Weighted1','GP-LCB']
NEW=['GP-Adaptive','KAN-Adaptive','KDE-Direct']
METHODS=BASE+NEW
FRACTION={2:.30,3:.50,4:.60,5:.70}
SEARCH=['best','top10','predictive','predictive_failure','search_failure','parameter_error','duplicate_rate','search_seconds']
FINAL=['single_energy','ensemble_energy','single_failure','ensemble_failure','validation_single','validation_ensemble','diversity']
LO,HI=np.asarray(st.GLO,float),np.asarray(st.GHI,float)

def read(p):
    with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in f.files}

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write_json(p,v):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,allow_nan=True))
    tmp.replace(p)

def save_csv(p,rows):
    if not rows:return
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def bounded(d):
    d=np.asarray(d,float)
    out=np.ones(d.shape)
    ok=np.isfinite(d)
    if np.any(d[ok]<0):raise ValueError('Negative discrepancy')
    out[ok]=d[ok]/(1+d[ok])
    return out

def unit(z):return 2*(z-LO)/(HI-LO)-1
def physical(x):return LO+(x+1)*(HI-LO)/2

def validate(z,d,n):
    if z.shape!=(n,4) or d.shape!=(n,) or not np.isfinite(z).all() or np.any(z<LO-1e-10) or np.any(z>HI+1e-10) or np.any(d[np.isfinite(d)]<0):
        raise ValueError('Invalid data shape, bounds or discrepancy')

def elite_density(z,d):
    # Repeated simulator evaluations at a setting share an empirical score;
    # failed evaluations count as 1 on the bounded loss scale.
    unique,idx,num=np.unique(z,axis=0,return_inverse=True,return_counts=True)
    total=np.bincount(idx,weights=bounded(d),minlength=len(unique))
    success=np.bincount(idx,weights=np.isfinite(d),minlength=len(unique))>0
    eligible=np.flatnonzero(success)
    if len(eligible)<12:raise RuntimeError('Insufficient successful distinct history')
    k=min(len(eligible),80,max(20,math.ceil(.25*len(eligible))))
    elite=eligible[np.argsort((total/num)[eligible],kind='stable')[:k]]
    centers=unit(unique[elite])
    # Full covariance, mild diagonal shrinkage and minimum kernel width.
    cov=np.cov(centers,rowvar=False)
    cov=(.9*cov+.1*np.diag(np.diag(cov)))*k**(-2/8)+.05**2*np.eye(4)
    return centers,cov

def adaptive_pool(z,d,key,j):
    n=20000; na=round(n*FRACTION[j]); nu=n-na
    # Uniform prefix is shared with the old uniform-pool generator.
    uniform=st.rng(key,5).uniform(LO,HI,(n,4))[:nu]
    centers,cov=elite_density(z,d)
    rg=st.rng(key,171)
    parts=[]; accepted=0
    for _ in range(100):
        size=max(256,2*(na-accepted))
        u=centers[rg.integers(len(centers),size=size)]+rg.multivariate_normal(np.zeros(4),cov,size)
        good=u[((u>=-1)&(u<=1)).all(axis=1)]
        parts.append(good);accepted+=len(good)
        if accepted>=na:break
    if accepted<na:raise RuntimeError('KDE truncation rejection limit')
    pool=np.vstack([uniform,physical(np.vstack(parts)[:na])])
    validate(pool,np.zeros(n),n)
    return pool,centers,cov,nu

def propose(z,d,key,j,m):
    pool,centers,cov,nu=adaptive_pool(z,d,key,j)
    rg=st.rng(key,6)
    beta=ess=math.nan
    if m=='KDE-Direct':
        ids=rg.choice(len(pool),100,replace=False)
    else:
        ok=np.isfinite(d)
        if m=='GP-Adaptive':
            scores,_,_=gp.gp(st.normalize(z[ok]),np.log1p(d[ok]),st.normalize(pool),False)
        elif m=='KAN-Adaptive':
            model=st.fit_surrogate(z,d,'KAN-Weighted1',int(st.rng(key,4).integers(2**31)))
            scores=st.predict(model,pool)
        else:raise ValueError(m)
        if scores.shape!=(20000,) or not np.isfinite(scores).all():raise ValueError('Invalid predictions')
        w,beta,ess=st.weights_for_ess(scores)
        ids=rg.choice(len(pool),100,replace=True,p=w)
    picks=np.vstack([pool[ids],st.rng(key,7).uniform(LO,HI,(25,4))])
    return picks,dict(centers=physical(centers),kernel_covariance=cov,beta=beta,
                      candidate_ess=ess,adaptive_fraction=FRACTION[j],
                      adaptive_selected_fraction=float((ids>=nu).mean()))

def sim_data(path,picks,key,stream,ref,scale,**extra):
    if path.exists():data=read(path)
    else:
        data=st.collect(picks,key,stream,ref,scale)
        st.atomic_save(path,**data,**extra)
    z=np.asarray(data['z']); d=np.asarray(data['d']).reshape(-1)
    validate(z,d,len(picks))
    if not np.array_equal(z,picks):raise RuntimeError('Changed candidate checkpoint: '+str(path))
    return z,d

def metrics(z,d,ev,truth,dups,seconds):
    ok=np.isfinite(d); vd=d[ok]; ed=ev[np.isfinite(ev)]
    return dict(best=float(vd.min()),top10=float(np.sort(vd)[:10].mean()),
                predictive=float(ed.mean()) if len(ed) else math.nan,
                predictive_failure=float(1-len(ed)/len(ev)),
                search_failure=float(1-ok.mean()),
                parameter_error=float(np.linalg.norm(z[ok][vd.argmin()]-truth)),
                duplicate_rate=float(np.mean(dups)),search_seconds=float(seconds))

def old_path(rel,m):return (SRC if m.startswith('KAN') else GP)/rel/m

def search_job(job):
    c,b,r,s,master,truth,folder=job
    rel=Path(f'case-{c}')/b/f'ref{r}-seed{s}'
    label=f'case={c} {b} ref={r} seed={s}'
    first=read(SRC/rel/'shared-initial.npz')
    iz=first['z']; id_=first['d'].reshape(-1)
    ref=read(SRC/f'case-{c}'/f'reference-{r}.npz')['summaries'][0]
    scale=read(ROOT/'my-full-run/scaler.npz')['scale']
    st.torch.set_num_threads(1)
    rows=[]
    for m in METHODS:
        base=dict(case=c,box=b,reference=r,seed=s,method=m)
        if m in BASE:
            p=old_path(rel,m); a=read(p/'accumulated.npz')
            z,d=a['z'],a['d'].reshape(-1)
            validate(z,d,625)
            if not np.array_equal(z[:125],iz) or not np.array_equal(d[:125],id_,equal_nan=True):
                raise RuntimeError('Baseline did not share initial data: '+str(p))
            v=json.loads((p/'final.json').read_text())
            rows.append(dict(**base,**{k:v[k] for k in SEARCH if k!='search_seconds'},
                             search_seconds=v['runtime_seconds']-v['evaluation_seconds']))
            continue
        p=folder/rel/m; p.mkdir(parents=True,exist_ok=True)
        done=p/'search.json'
        if done.exists():
            rows.append(json.loads(done.read_text()));continue
        z,d=iz.copy(),id_.copy();dups=[];seconds=0.
        for j in range(2,6):
            key=(master,r,s,j); path=p/f'round-{j}.npz'
            if path.exists():
                a=read(path);pz,pd=a['z'],a['d'].reshape(-1)
                validate(pz,pd,125);seconds+=float(a['round_seconds'])
            else:
                start=time.monotonic()
                picks,diag=propose(z,d,key,j,m)
                a=st.collect(picks,key,10,ref,scale)
                pz,pd=a['z'],a['d'].reshape(-1)
                validate(pz,pd,125)
                if not np.array_equal(pz,picks):raise RuntimeError('Simulator changed parameters')
                dt=time.monotonic()-start;seconds+=dt
                st.atomic_save(path,**a,**diag,round_seconds=dt)
            dups.append(1-len(np.unique(pz,axis=0))/125)
            z,d=np.vstack([z,pz]),np.r_[d,pd]
            print(f'{label} {m} round {j}/5 best={np.min(d[np.isfinite(d)]):.4f}',flush=True)
        validate(z,d,625)
        st.atomic_save(p/'accumulated.npz',z=z,d=d)
        selected=st.best_distinct(z,d,5)
        if selected.shape!=(5,4):raise RuntimeError('Too few distinct settings')
        _,ev=sim_data(p/'predictive.npz',np.repeat(selected,10,axis=0),(master,r,s,6),11,ref,scale)
        row=dict(**base,**metrics(z,d,ev,truth,dups,seconds))
        write_json(done,row);rows.append(row)
    return rows

def select_ensemble(z,d):
    # Select 24 distinct settings using observed history (same rule for all
    # methods), then rank independently using five NEW replicates each.
    shortlist=st.best_distinct(z,d,24)
    if shortlist.shape!=(24,4):raise RuntimeError('Fewer than 24 distinct successful settings')
    return shortlist

def mixture_energy(target, components):
    # Stratified estimator of energy distance for the equally weighted
    # mixture. Use unbiased within-component pair means (no self pairs).
    k=len(components)
    cross=np.mean([cdist(target,a).mean() for a in components])
    self_term=sum(pdist(a).mean() for a in components)
    self_term+=2*sum(cdist(components[i],components[j]).mean()
                     for i in range(k) for j in range(i))
    return float(2*cross-pdist(target).mean()-self_term/k**2)

def final_job(job):
    c,b,r,s,master,truth,folder=job
    rel=Path(f'case-{c}')/b/f'ref{r}-seed{s}'
    label=f'case={c} {b} ref={r} seed={s}'
    ref=read(SRC/f'case-{c}'/f'reference-{r}.npz')['summaries'][0]
    scale=read(ROOT/'my-full-run/scaler.npz')['scale']
    # Targets are independent of calibration, shared over methods and seeds.
    targets=[]
    for h,xy in enumerate(held.TEST):
        path=folder/'targets'/f'case-{c}-ref{r}-condition{h}.npz'
        a=read(path);targets.append(a['paths'])
    out=[]
    for m in METHODS:
        p=folder/rel/m;p.mkdir(parents=True,exist_ok=True)
        done=p/'ensemble.json'
        if done.exists():out.append(json.loads(done.read_text()));continue
        a=read((old_path(rel,m) if m in BASE else p)/'accumulated.npz')
        shortlist=select_ensemble(a['z'],a['d'].reshape(-1))
        # Disjoint from search and old five-setting predictive experiment.
        _,d=sim_data(p/'shortlist-validation.npz',np.repeat(shortlist,5,axis=0),
                     (master,r,s,17017),11,ref,scale)
        score=bounded(d).reshape(24,5).mean(axis=1)
        ids=np.argsort(score,kind='stable')[:12]
        chosen=shortlist[ids]
        st.atomic_save(p/'selected-12.npz',z=chosen,validation_loss=score[ids],all_z=shortlist,all_loss=score)
        hrows=[]
        for h,xy in enumerate(held.TEST):
            hp=p/f'heldout-{h}.json'
            if hp.exists():hrows.append(json.loads(hp.read_text()));continue
            # 48 rollouts for one configuration and 48 for the uniform
            # mixture of 12 configurations (4 fresh draws each).
            single,sf,_=held.simulate(chosen[0],xy,48,[17018,c,r,s,h,0])
            sample=[held.simulate(z,xy,4,[17018,c,r,s,h,1,i]) for i,z in enumerate(chosen)]
            ef=float(np.mean([v[1] for v in sample]))
            v=dict(x=xy[0],y=xy[1],single_energy=held.energy(targets[h],single),
                   ensemble_energy=mixture_energy(targets[h],[v[0] for v in sample]),single_failure=sf,ensemble_failure=ef)
            write_json(hp,v);hrows.append(v)
        row=dict(case=c,box=b,reference=r,seed=s,method=m,
                 **{k:float(np.mean([v[k] for v in hrows])) for k in FINAL[:4]},
                 validation_single=float(score[ids[0]]),validation_ensemble=float(score[ids].mean()),
                 diversity=float(pdist(chosen).mean()))
        write_json(done,row);out.append(row)
        print(f'{label} {m} held-out single={row["single_energy"]:.4f} ensemble={row["ensemble_energy"]:.4f}',flush=True)
    return out

def target_job(job):
    c,r,h,truth,folder=job
    p=folder/'targets'/f'case-{c}-ref{r}-condition{h}.npz'
    if not p.exists():
        a,fail,_=held.simulate(truth,held.TEST[h],96,[17019,c,r,h])
        st.atomic_save(p,paths=a,failure=fail)
    return c,r,h

def report(rows,folder,metrics_,prefix):
    rows.sort(key=lambda v:(v['case'],v['reference'],v['box'],v['seed'],v['method']))
    save_csv(folder/f'{prefix}runs.csv',rows)
    summary=[];pairs=[]
    for b in ['pooled']+sorted({v['box'] for v in rows}):
        q=[v for v in rows if b=='pooled' or v['box']==b]
        refs=sorted({(v['case'],v['reference']) for v in q})
        for m in METHODS:
            vals=[v for v in q if v['method']==m]
            summary.append(dict(box=b,method=m,**{k:float(np.mean([v[k] for v in vals])) for k in metrics_}))
        for m,base in [('GP-Adaptive','GP-Weighted1'),('KAN-Adaptive','KAN-Weighted1'),
                       ('GP-Adaptive','KDE-Direct'),('KAN-Adaptive','KDE-Direct'),
                       ('GP-Adaptive','GP-LCB'),('KAN-Adaptive','GP-LCB'),
                       ('KAN-Adaptive','GP-Adaptive')]:
            for k in metrics_:
                diffs=[]
                for c,r in refs:
                    mean=lambda method:np.mean([v[k] for v in q if (v['case'],v['reference'],v['method'])==(c,r,method)])
                    diffs.append(mean(m)-mean(base))
                d=np.asarray(diffs);n=len(d)
                half=t.ppf(.975,n-1)*d.std(ddof=1)/np.sqrt(n) if n>1 else math.nan
                pairs.append(dict(box=b,method=m,baseline=base,metric=k,difference=float(d.mean()),
                                  ci_low=float(d.mean()-half),ci_high=float(d.mean()+half),
                                  wins=int((d<0).sum()),references=n))
    save_csv(folder/f'{prefix}summary.csv',summary);save_csv(folder/f'{prefix}paired.csv',pairs)
    print((folder/f'{prefix}summary.csv').read_text(),flush=True)

def execute(ex,fn,jobs,phase):
    rows=[];start=time.monotonic()
    futures=[ex.submit(fn,j) for j in jobs]
    for i,f in enumerate(as_completed(futures),1):
        v=f.result()
        if isinstance(v,list):rows.extend(v)
        print(f'[{phase} {i}/{len(jobs)}] {(time.monotonic()-start)/60:.1f} min',flush=True)
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--check',action='store_true')
    p.add_argument('--all-boxes',action='store_true')
    p.add_argument('--search-only',action='store_true')
    args=p.parse_args()
    if args.workers<1:p.error('workers must be positive')
    if not (st.N==125 and st.POOL_SIZE==20000 and st.TARGET_ESS==200 and st.N_GLOBAL==25 and st.N_FOCUSED==100):
        raise RuntimeError('Stage 7 constants changed')
    cfg=json.loads((SRC/'config.json').read_text())
    if [cfg[k] for k in ('rounds','references_per_case','seeds')]!=[5,3,2] or len(cfg['rates'])!=3:
        raise RuntimeError('Expected full Stage 8 design')
    for name,h in cfg.get('hashes',{}).items():
        path=ROOT/'my-full-run/scaler.npz' if name=='scaler.npz' else Path(name)
        if digest(path)!=h:raise RuntimeError(f'Stage 8 input changed: {path}')
    folder=ROOT/('stage17-adaptive'+('-all' if args.all_boxes else '-original')+('-smoke' if args.smoke else ''))
    groups=[(c+1,b,r,s) for c,r,s in np.ndindex(3,3,2) for b in (['original','inside','mild'] if args.all_boxes else ['original'])]
    if args.smoke:groups=groups[:1]
    hashes={str(p):digest(p) for p in (Path(__file__),Path(st.__file__),Path(gp.__file__),
              Path(held.__file__),Path(held.lv.__file__),SRC/'config.json',ROOT/'my-full-run/scaler.npz')}
    jobs=[]
    for c,b,r,s in groups:
        rel=Path(f'case-{c}')/b/f'ref{r}-seed{s}'
        p=SRC/rel/'shared-initial.npz'; initial=read(p)
        iz,id_=initial['z'],initial['d'].reshape(-1)
        validate(iz,id_,125)
        hashes[str(p)]=digest(p)
        p=SRC/f'case-{c}'/f'reference-{r}.npz';hashes[str(p)]=digest(p)
        for m in BASE:
            p=old_path(rel,m)
            v=json.loads((p/'final.json').read_text())
            if (v['reference'],v['seed'],v['method'],v['attempts'],v['predictive_attempts'])!=(r,s,m,625,50):
                raise RuntimeError('Unmatched baseline: '+str(p))
            a=read(p/'accumulated.npz');z,d=a['z'],a['d'].reshape(-1)
            validate(z,d,625)
            if not np.array_equal(z[:125],iz) or not np.array_equal(d[:125],id_,equal_nan=True):
                raise RuntimeError('Initial evidence mismatch: '+str(p))
            ev=read(p/'predictive.npz')
            validate(ev['z'],ev['d'].reshape(-1),50)
            for name in ('accumulated.npz','predictive.npz','final.json'):
                hashes[str(p/name)]=digest(p/name)
        jobs.append((c,b,r,s,cfg['master']+c-1,np.log(cfg['rates'][c-1]),folder))
    targets=[(c,r,h,np.log(cfg['rates'][c-1]),folder) for c,r in sorted({(j[0],j[2]) for j in jobs}) for h in range(len(held.TEST))]
    print(f'Checked {len(jobs)} groups. Search: {len(jobs)*3*550:,} new calls. '
          f'Additional 12-setting evaluation: {len(jobs)*6*(120+96*len(held.TEST))+len(targets)*96:,} calls.',flush=True)
    if args.check:return
    folder.mkdir(parents=True,exist_ok=True);(folder/'targets').mkdir(exist_ok=True)
    config=dict(hashes=hashes,groups=groups,pool=20000,ess=200,adaptive_fraction=FRACTION,
                shortlist=24,validation_replicates=5,ensemble_size=12,target_rollouts=96,rollouts_per_endpoint=48)
    manifest=folder/'config.json'
    if manifest.exists() and json.loads(manifest.read_text())!=json.loads(json.dumps(config)):
        raise RuntimeError('Inputs/config changed; move old output before restarting')
    write_json(manifest,config)
    start=time.monotonic()
    with ProcessPoolExecutor(min(args.workers,len(jobs)),mp_context=mp.get_context('spawn')) as ex:
        try:
            rows=execute(ex,search_job,jobs,'search')
            report(rows,folder,SEARCH,'search-')
            if not args.search_only:
                execute(ex,target_job,targets,'targets')
                rows=execute(ex,final_job,jobs,'evaluation')
                report(rows,folder,FINAL,'')
        except KeyboardInterrupt:
            # Python 3.12 has no public terminate_workers method.
            # Terminate only this executor's children; checkpoint files are atomic.
            children=list((ex._processes or {}).values())
            for proc in children:
                if proc.is_alive():proc.terminate()
            print('Interrupted. Completed checkpoints retained; rerun the same command.',flush=True)
            return
    print(f'Saved {folder}. Elapsed {(time.monotonic()-start)/60:.1f} min',flush=True)
if __name__=='__main__':main()
