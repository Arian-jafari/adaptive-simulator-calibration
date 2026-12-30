"""BOLFI paper-based reproduction: Gutmann & Corander, JMLR 2016, sec 6.
Uses constant-mean ARD RBF GP, eq 45 stochastic LCB (sec 6.1, 6.4.3),
eq 47 threshold likelihood. Not the authors' original executable.
Choices: log1p discrepancy (same as Stage 9), shared initial evidence,
10% local acquisition tolerance, truncated diagonal Gaussian, uniform
log-space prior over the selected domain. No extra uniform acquisitions.
Posterior draws use randomized Sobol importance quadrature (uniform prior).
Search and held-out comparisons reuse Stages 8/9/15, with no refits of baselines.
"""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[v]='1'
import argparse, csv, hashlib, json, math, time, multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import log_ndtr, logsumexp
from scipy.stats import qmc, truncnorm, t as student_t
from scipy.spatial.distance import cdist
import run_stage7 as st
import run_stage15 as held

ROOT=Path('results')
SRC=ROOT/'stage8-generalization'
GP=ROOT/'stage9-gp'
HOLD=ROOT/'stage15-heldout'
BASE=['GP-Weighted1','KAN-Weighted1','GP-LCB']
MET=['best','top10','predictive','parameter_error','search_failure','predictive_failure','validation_loss','energy','heldout_failure']
GLO,GHI=np.asarray(st.GLO),np.asarray(st.GHI)

def read_npz(path):
    with np.load(path,allow_pickle=False) as f: return {k:f[k] for k in f.files}

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def atomic_json(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=True))
    tmp.replace(path)

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

def unit(z): return 2*(np.asarray(z)-GLO)/(GHI-GLO)-1
def physical(x): return GLO+(np.asarray(x)+1)*(GHI-GLO)/2

class RBF:
    """MML fit of constant-mean squared exponential GP, independent noise."""
    def __init__(self,z,d,previous=None):
        d=np.asarray(d); ok=np.isfinite(d)&(d>=0)
        if ok.sum()<5: raise RuntimeError('Insufficient successful initial evidence')
        self.x=unit(z[ok]); y=np.log1p(d[ok])
        self.mean=float(y.mean()); self.scale=max(float(y.std()),1e-6)
        self.y=(y-self.mean)/self.scale
        n=len(y); self.n=n
        diffs=np.square(self.x[:,None,:]-self.x[None,:,:])
        def objective(h,ret=False):
            ell=np.exp(h[:4]); sig,noise=np.exp(h[4:6])
            sq=diffs/ell**2
            K0=sig*np.exp(-.5*sq.sum(2))
            K=K0.copy(); K.flat[::n+1]+=noise+1e-8
            L=cho_factor(K,lower=True,check_finite=False)
            a=cho_solve(L,self.y,check_finite=False)
            if ret:return L,a
            val=.5*self.y@a+np.log(np.diag(L[0])).sum()
            A=.5*(cho_solve(L,np.eye(n),check_finite=False)-np.outer(a,a))
            grad=np.r_[[np.sum(A*K0*sq[:,:,j]) for j in range(4)],
                        np.sum(A*K0),np.trace(A)*noise]
            return val,grad
        init=np.log([.6]*4+[1.,.1]) if previous is None else previous
        opt=minimize(objective,init,jac=True,method='L-BFGS-B',
                     bounds=[(-5,3)]*4+[(-7,4),(-12,2)],options={'maxiter':60})
        if not np.isfinite(opt.fun): raise RuntimeError('Nonfinite GP optimum')
        self.converged=bool(opt.success); self.h=opt.x
        self.L,self.a=objective(opt.x,True)
        self.ell=np.exp(self.h[:4]); self.sig,self.noise=np.exp(self.h[4:6])
        self.kappa=np.sqrt(2*np.log(max(n,1)**4*np.pi**2/(3*.1))) # d=4, eq 45

    def predict(self,x):
        x=np.atleast_2d(x); mu=[]; var=[]
        for i in range(0,len(x),1024):
            k=self.sig*np.exp(-.5*cdist(self.x/self.ell,x[i:i+1024]/self.ell,'sqeuclidean'))
            mu.append(self.a@k)
            v=solve_triangular(self.L[0],k,lower=True,check_finite=False)
            var.append(np.maximum(self.sig-(v*v).sum(0),1e-10))
        return np.concatenate(mu),np.concatenate(var)

    def acquisition(self,x):
        mu,v=self.predict(x); return mu-self.kappa*np.sqrt(v)

    def acq_grad(self,x):
        diff=self.x-x
        k=self.sig*np.exp(-.5*np.sum((diff/self.ell)**2,axis=1))
        dk=k[:,None]*diff/self.ell**2
        ki=cho_solve(self.L,k,check_finite=False)
        v=max(self.sig-k@ki,1e-10)
        return float(k@self.a-self.kappa*np.sqrt(v)),dk.T@self.a+self.kappa*(dk.T@ki)/np.sqrt(v)

def acquire(model,lo,hi,n,rng):
    # Continuous minimization, with Sobol multi-start only to initialize optimizers.
    starts=qmc.scale(qmc.Sobol(4,scramble=True,seed=int(rng.integers(2**31))).random_base2(8),lo,hi)
    scores=model.acquisition(starts)
    ids=np.argsort(scores)[:8]
    center=starts[ids[0]].copy(); value=float(scores[ids[0]])
    for i in ids:
        opt=minimize(model.acq_grad,starts[i],jac=True,method='L-BFGS-B',
                     bounds=list(zip(lo,hi)),options={'maxiter':80})
        if np.isfinite(opt.fun) and opt.fun<value: center,value=opt.x,float(opt.fun)
    # First connected coordinate interval within tolerance of the minimum.
    tol=.10*max(1.,abs(value))
    widths=[]
    for j in range(4):
        endpoints=[]
        for bound in (lo[j],hi[j]):
            grid=np.linspace(center[j],bound,65)
            xx=np.repeat(center[None,:],len(grid),axis=0); xx[:,j]=grid
            gap=model.acquisition(xx)-value-tol
            bad=np.flatnonzero(gap>0)
            if len(bad) and bad[0]>0:
                i=int(bad[0]); a,b=grid[i-1:i+1]
                end=a+(b-a)*(-gap[i-1])/(gap[i]-gap[i-1])
            else: end=bound
            endpoints.append(end)
        widths.append(max(.001*(hi[j]-lo[j]),.5*(endpoints[1]-endpoints[0])))
    sd=np.array(widths)
    samples=truncnorm.rvs((lo-center)/sd,(hi-center)/sd,loc=center,scale=sd,
                         size=(n,4),random_state=rng)
    return physical(samples),physical(center),sd,value

def posterior(model,d,lo,hi,rng):
    # Eq 47. Threshold fixed by empirical 10th percentile of final successes.
    # Uniform log-space prior. QMC importance weights proportional to likelihood.
    threshold=float(np.quantile(np.log1p(d[np.isfinite(d)]),.10))
    pool=qmc.scale(qmc.Sobol(4,scramble=True,seed=int(rng.integers(2**31))).random_base2(16),lo,hi)
    mu,var=model.predict(pool)
    logw=log_ndtr(((threshold-model.mean)/model.scale-mu)/np.sqrt(var+model.noise))
    w=np.exp(logw-logsumexp(logw))
    ess=float(1/(w@w))
    draws=physical(pool[rng.choice(len(pool),1000,p=w,replace=True)])
    return draws,ess,float(np.expm1(threshold))

def loss(d):
    d=np.asarray(d); v=np.ones(d.shape)
    ok=np.isfinite(d); v[ok]=d[ok]/(1+d[ok]); return v

def job_path(c,b,r,s):
    return Path(f'case-{c}')/b/f'ref{r}-seed{s}'

def run_job(arg):
    c,b,r,s,master,truth,box,folder,batch,fixed=arg
    rel=job_path(c,b,r,s); folder=Path(folder)/rel
    folder.mkdir(parents=True,exist_ok=True)
    done=folder/'final.json'
    if done.exists(): return json.loads(done.read_text())
    first=read_npz(SRC/rel/'shared-initial.npz')
    z=first['z'].copy(); d=first['d'].copy().reshape(-1)
    ref=read_npz(SRC/f'case-{c}'/f'reference-{r}.npz')['summaries'][0]
    scale=read_npz(ROOT/'my-full-run/scaler.npz')['scale']
    lo,hi=(unit(box[0]),unit(box[1])) if fixed else (np.full(4,-1.),np.full(4,1.))
    t0=time.perf_counter(); prev=None; fits=0; nonconverged=0
    for j in range(2,6):
        for k in range(125//batch):
            p=folder/f'round-{j}-batch-{k}.npz'
            if p.exists():
                data=read_npz(p); prev=data['gp_h']; nonconverged+=int(not data['gp_ok'])
            else:
                model=RBF(z,d,prev); prev=model.h; nonconverged+=int(not model.converged)
                rng=np.random.default_rng([160016,c,r,s,j,k])
                picks,center,sd,value=acquire(model,lo,hi,batch,rng)
                if np.any(picks<physical(lo)-1e-9) or np.any(picks>physical(hi)+1e-9):
                    raise RuntimeError('Proposal out of bounds')
                # Same Stage 9 stream for full batches. Subbatches have distinct streams.
                key=(master,r,s,j) if batch==125 else (master,r,s,j,k)
                data=st.collect(picks,key,10,ref,scale)
                st.atomic_save(p,**data,gp_h=prev,gp_ok=model.converged,
                               acquisition_center=center,acquisition_sd=sd,acquisition_min=value)
            z=np.vstack([z,data['z']]); d=np.r_[d,np.asarray(data['d']).reshape(-1)]; fits+=1
        print(f'case={c} {b} ref={r} seed={s} round={j}/5 best={np.min(d[np.isfinite(d)]):.4f}',flush=True)
    assert len(d)==625
    selected=st.best_distinct(z,d,5)
    if len(selected)!=5: raise RuntimeError('Fewer than five distinct successful settings')
    ep=folder/'predictive.npz'
    if not ep.exists():
        ev=st.collect(np.repeat(selected,10,axis=0),(master,r,s,6),11,ref,scale)
        st.atomic_save(ep,**ev)
    ev=read_npz(ep); best_z,val=held.select(ep)
    pp=folder/'posterior.npz'
    if not pp.exists():
        model=RBF(z,d,prev)
        draws,ess,threshold=posterior(model,d,lo,hi,np.random.default_rng([160017,c,r,s]))
        st.atomic_save(pp,z=draws,ess=ess,threshold=threshold,gp_h=model.h)
    post=read_npz(pp)
    hp=folder/'heldout.json'
    if hp.exists(): hrows=json.loads(hp.read_text())
    else:
        hrows=[]
        for h,xy in enumerate(held.TEST):
            x,xf,_=held.simulate(truth,xy,100,[151501,c,r,h])
            y,yf,_=held.simulate(best_z,xy,100,[160018,c,r,s,list(('original','inside','mild')).index(b),h])
            hrows.append(dict(x=xy[0],y=xy[1],energy=held.energy(x,y),failure=yf,target_failure=xf))
        atomic_json(hp,hrows)
    ok=np.isfinite(d); ed=np.asarray(ev['d']).reshape(-1)
    eok=np.isfinite(ed)
    row=dict(case=c,box=b,reference=r,seed=s,method='BOLFI-Fixed' if fixed else 'BOLFI-Broad',
             attempts=len(d),best=float(d[ok].min()),top10=float(np.sort(d[ok])[:10].mean()),
             parameter_error=float(np.linalg.norm(z[ok][np.argmin(d[ok])]-truth)),
             search_failure=float(1-ok.mean()),predictive=float(ed[eok].mean()) if eok.any() else math.nan,
             predictive_failure=float(1-eok.mean()),validation_loss=val,
             energy=float(np.mean([v['energy'] for v in hrows])),
             heldout_failure=float(np.mean([v['failure'] for v in hrows])),
             posterior_mae=float(np.mean(np.abs(post['z']-truth))),posterior_ess=float(post['ess']),
             posterior_threshold=float(post['threshold']),gp_fits=fits+1,gp_nonconverged=nonconverged,
             worker_seconds=time.perf_counter()-t0)
    st.atomic_save(folder/'accumulated.npz',z=z,d=d)
    atomic_json(done,row); return row

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--batch-size',type=int,default=125,choices=[1,5,25,125])
    p.add_argument('--all-boxes',action='store_true')
    p.add_argument('--fixed-support',action='store_true')
    p.add_argument('--check',action='store_true')
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if a.workers<1:p.error('workers must be positive')
    cfg=json.loads((SRC/'config.json').read_text())
    assert [cfg[k] for k in ('rounds','references_per_case','seeds')]==[5,3,2]
    # Verify original calibration and held-out implementation identities.
    for name,h in cfg.get('hashes',{}).items():
        path=ROOT/'my-full-run/scaler.npz' if name=='scaler.npz' else Path(name)
        if not path.exists() or digest(path)!=h: raise RuntimeError(f'Stage 8 code/data changed: {path}')
    manifest15=json.loads((HOLD/'manifest.json').read_text())
    if manifest15['script']!=digest(held.__file__) or manifest15['simulator']!=digest(held.lv.__file__):
        raise RuntimeError('Stage 15 simulator/evaluation has changed')
    with (HOLD/'details.csv').open() as f: prior=list(csv.DictReader(f))
    prior_index={}
    for v in prior:
        key=(int(v['case']),v['box'],int(v['reference']),int(v['seed']),v['method'])
        prior_index.setdefault(key,[]).append(v)
    mode='fixed' if a.fixed_support else 'broad'
    folder=ROOT/f'stage16-bolfi-{mode}-b{a.batch_size}'
    folder=folder.with_name(folder.name+('-all' if a.all_boxes else '-original')+('-smoke' if a.smoke else ''))
    jobs=[]; old=[]; hashes={}
    for c,r,s in np.ndindex(3,3,2):
        c+=1; truth=np.log(cfg['rates'][c-1])
        for b in (['original','inside','mild'] if a.all_boxes else ['original']):
            rel=job_path(c,b,r,s)
            initial=SRC/rel/'shared-initial.npz'; ini=read_npz(initial)
            if ini['z'].shape!=(125,4) or np.asarray(ini['d']).size!=125: raise ValueError(initial)
            hashes[str(initial)]=digest(initial)
            refpath=SRC/f'case-{c}'/f'reference-{r}.npz'; hashes[str(refpath)]=digest(refpath)
            for m in BASE:
                path=(SRC if m.startswith('KAN') else GP)/rel/m
                v=json.loads((path/'final.json').read_text()); hashes[str(path/'final.json')]=digest(path/'final.json')
                hashes[str(path/'predictive.npz')]=digest(path/'predictive.npz')
                if (v['attempts'],v['predictive_attempts'])!=(625,50): raise ValueError(path)
                z,val=held.select(path/'predictive.npz')
                h=prior_index.get((c,b,r,s,m),[])
                if len(h)!=8 or {(int(x['x']),int(x['y'])) for x in h}!=set(held.TEST): raise ValueError(f'Incomplete Stage 15: {rel}/{m}')
                if any(not np.allclose(json.loads(x['log_rates']),z,atol=1e-12,rtol=0) for x in h): raise ValueError('Stage 15 selected configuration differs')
                row=dict(case=c,box=b,reference=r,seed=s,method=m,attempts=625,
                         **{k:v[k] for k in MET[:6]},validation_loss=val,
                         energy=float(np.mean([float(x['energy']) for x in h])),
                         heldout_failure=float(np.mean([float(x['failure']) for x in h])),
                         posterior_mae=math.nan,posterior_ess=math.nan,posterior_threshold=math.nan,
                         gp_fits=math.nan,gp_nonconverged=math.nan,worker_seconds=v['runtime_seconds'])
                old.append(row)
            jobs.append((c,b,r,s,cfg['master']+c-1,truth,cfg['boxes'][b],str(folder),a.batch_size,a.fixed_support))
    if a.smoke: jobs=jobs[:1]; old=old[:len(BASE)]
    print(f'Inputs checked. {len(jobs)} BOLFI runs, {len(jobs)*2150:,} new simulator calls (500 search + 50 validation + 1600 held-out per run).',flush=True)
    if a.check:return
    folder.mkdir(parents=True,exist_ok=True)
    manifest=dict(script=digest(__file__),holdout=digest(HOLD/'details.csv'),source=digest(SRC/'config.json'),
                  hashes=hashes,batch=a.batch_size,fixed=a.fixed_support,groups=[list(j[:4]) for j in jobs])
    cp=folder/'config.json'
    if cp.exists() and json.loads(cp.read_text())!=manifest: raise RuntimeError('Inputs changed; use a new output directory')
    atomic_json(cp,manifest)
    start=time.monotonic(); new=[]
    with ProcessPoolExecutor(min(a.workers,len(jobs)),mp_context=mp.get_context('spawn')) as ex:
        for i,f in enumerate(as_completed([ex.submit(run_job,j) for j in jobs]),1):
            new.append(f.result()); print(f'[{i}/{len(jobs)}] {(time.monotonic()-start)/60:.1f} min',flush=True)
    rows=old+new
    write_csv(folder/'runs.csv',rows)
    summaries=[]; pairs=[]
    for b in ['pooled']+sorted(set(x['box'] for x in rows)):
        q=[v for v in rows if b=='pooled' or v['box']==b]
        methods=BASE+[new[0]['method']]
        ref=sorted(set((v['case'],v['reference']) for v in q))
        for m in methods:
            x=[v for v in q if v['method']==m]
            summaries.append(dict(box=b,method=m,**{k:float(np.mean([v[k] for v in x])) for k in MET}))
        for m in BASE:
            for k in MET:
                diff=[]
                for c,r in ref:
                    vals=lambda method:np.mean([v[k] for v in q if (v['case'],v['reference'],v['method'])==(c,r,method)])
                    diff.append(vals(m)-vals(methods[-1]))
                d=np.asarray(diff)
                half=student_t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d)) if len(d)>1 else math.nan
                pairs.append(dict(box=b,method=m,baseline=methods[-1],metric=k,difference=d.mean(),
                                 ci_low=d.mean()-half,ci_high=d.mean()+half,wins=int((d<0).sum()),references=len(d)))
    write_csv(folder/'summary.csv',summaries); write_csv(folder/'paired.csv',pairs)
    print((folder/'summary.csv').read_text());print('Saved',folder)
if __name__=='__main__':main()
