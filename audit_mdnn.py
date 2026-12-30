"""Independent cross-check of frozen Stage 2 results. No model fitting."""
import json
import hashlib
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp
from mdnn import ROOT, MDNN, torch
from summarize_mdnn import read, MET, REF
from lv_mdnn import SPLITS, EXPECTED, choices
from lv_dataset import BOXES, load, execute, stream
import lotka_volterra as lv


def independent(logw,mu,L,z):
    # Double-precision SciPy, one component at a time.
    out=[]
    for w,m,a,point in zip(logw,mu,L,z):
        terms=[]
        for weight,location,factor in zip(w,m,a):
            assert np.all(factor.diagonal()>0) and not np.triu(factor,1).any()
            v=solve_triangular(factor,point-location,lower=True)
            terms.append(weight-.5*(v@v)-np.log(factor.diagonal()).sum()-2*np.log(2*np.pi))
        out.append(-logsumexp(terms))
    return np.array(out)


def check_prior():
    for line in (ROOT/"logs/prior.sha256").read_text().splitlines():
        digest,path=line.split("  ",1)
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest


from pathlib import Path


@torch.no_grad()
def audit():
    check_prior()
    obs=load(REF/"observations.npz")
    ref=obs["summaries"][obs["success"]]
    assert len(ref)==20
    for i in range(len(obs["success"])):
        r=execute(np.log(lv.RATES),stream(20261222,i,"reference"),200000)
        np.testing.assert_equal(obs["paths"][i],r["paths"])
        np.testing.assert_equal(obs["summaries"][i],r["summaries"])
    count=attempts=0
    for name in BOXES:
        parts=[]
        for split in SPLITS.values():
            blocks=[]
            for seed in split:
                d=load(Path("results/stage1-lv-dataset/datasets")/f"{name}-{seed}.npz")
                idx=d["B"] & d["success"]
                blocks.append({k:d[k][idx] for k in ["attempt_id","summaries","z"]})
            parts.append({k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]})
        assert len(set(np.concatenate([b["attempt_id"] for b in parts])))==EXPECTED[name]
        tr,va,te=parts
        rows=read(MET/f"models-{name}.csv")
        assert len(rows)==13
        for k in ("1","4"):
            scores={t:np.mean([float(r["val"]) for r in rows if r["k"]==k and r["transform"]==t])
                    for t in ("standard","log1p")}
            assert choices(name)[k]["selected"]==min(scores,key=scores.get)
        for r in rows:
            tag=r["tag"]
            out=load(MET/f"{tag}.npz")
            np.testing.assert_equal(out["uid"],te["attempt_id"])
            np.testing.assert_equal(out["z"],te["z"])
            n=len(out["uid"])
            if int(r["k"]):
                path=ROOT/"checkpoints"/tag
                model=MDNN.load(path.with_suffix(".pt"))
                hist=read(path.with_suffix(".csv"))
                assert abs(min(float(a["val"]) for a in hist)-float(r["val"]))<1e-5
                x=tr["summaries"].copy()
                if r["transform"]=="log1p":
                    x[:,:2]=np.log1p(x[:,:2])
                for a,b in [(x,model.xm),(tr["z"],model.zm)]:
                    np.testing.assert_allclose(a.mean(0),b,atol=2e-6,rtol=1e-5)
                for a,b in [(x,model.xs),(tr["z"],model.zs)]:
                    np.testing.assert_allclose(a.std(0),b,atol=2e-6,rtol=1e-5)
                q=model(torch.Tensor(te["summaries"]))
                w,m,L=[a.double().numpy() for a in q]
                for part,key in [(tr,"train"),(va,"val")]:
                    v=-model(torch.Tensor(part["summaries"])).log_prob(torch.Tensor(part["z"])).mean()
                    np.testing.assert_allclose(v,float(r[key]),rtol=1e-5)
                rq=model(torch.Tensor(ref))
                np.testing.assert_allclose(rq.sample(1024,306),load(REF/f"{tag}.npz")["samples"])
            else:
                z=tr["z"]
                m=np.tile(z.mean(0),(n,1,1))
                L=np.tile(np.linalg.cholesky(np.cov(z.T,bias=True)),(n,1,1,1))
                w=np.zeros((n,1))
            nll=independent(w,m,L,te["z"].astype(np.float32).astype(float))
            np.testing.assert_allclose(nll,out["nll"],atol=3e-5,rtol=2e-5)
            np.testing.assert_allclose(nll.mean(),float(r["test"]),rtol=1e-5)
            np.testing.assert_allclose(np.exp(w).sum(1),1,atol=1e-6)
            rd=load(REF/f"{tag}.npz")
            lo,hi=np.array(BOXES[name]).T
            samples=rd["samples"]
            np.testing.assert_equal(((samples<lo)|(samples>hi)).any(-1).mean(0),rd["outside"])
            np.testing.assert_allclose(np.linalg.norm(rd["mean"]-np.log(lv.RATES),axis=1),rd["distance"])
            pred=load(REF/f"{tag}-predictive.npz")
            np.testing.assert_equal(pred["z"],samples[0,:5])
            for i in range(5):
                replay=execute(pred["z"][i],stream(20261223,i,"simulation"),200000)
                for key in ["paths","success","events","failure","summaries"]:
                    np.testing.assert_equal(pred[key][i],replay[key])
                attempts+=1
            count+=n
        print(name,"passed",flush=True)
    print(count,"SciPy test log densities verified, 20 references and",attempts,"predictive attempts replayed")
    assert attempts==325
    for ext in ("png","pdf"):
        assert len(list((ROOT/"figures").glob("*."+ext)))==12


if __name__=="__main__":
    audit()
