"""Three known conditional laws with independent data splits."""
import numpy as np
from mdnn import torch
from mdnn import ROOT, Mixture
from train_mdnn import fit, scores, DEV, write_csv

CASES = ["Gaussian","Bimodal","Banana"]


def generate(case,n,seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n,9,generator=g)
    m = .6*x[:,:4] + .2*x[:,4:8]
    L = torch.tensor([[.65,0,0,0],[.44,.45,0,0],[.1,-.16,.48,0],[.2,.15,-.1,.45]])
    if case=="Banana":
        a = torch.randn(n,4,generator=g)
        z = m+a*torch.tensor([1.,.32,.5,.5])
        z[:,1] += .75*(a[:,0].square()-1)
        base = Mixture(torch.zeros(n,1),torch.zeros(n,1,4),
                       torch.diag(torch.tensor([1.,.32,.5,.5])).expand(n,1,4,4))
        logp = base.log_prob(a*torch.tensor([1.,.32,.5,.5]))
        cov = torch.diag(torch.tensor([1.,.32**2+2*.75**2,.25,.25])).expand(n,4,4)
        return (x,z),m,cov,logp
    if case=="Bimodal":
        shift = torch.tensor([2.,.8,0.,0.])
        means = torch.stack([m-shift,m+shift],1)
        lw = torch.stack([x[:,8],-x[:,8]],1).log_softmax(1)
    else:
        means,lw = m[:,None],torch.zeros(n,1)
    q = Mixture(lw,means,L.expand(n,lw.shape[1],4,4))
    z = q.sample(1,10000+seed)[0]
    return (x,z),*q.moments(),q.log_prob(z)


if __name__=="__main__":
    root = ROOT/"synthetic"
    rows = []
    for i,case in enumerate(CASES):
        train,val,test = [generate(case,n,500+10*i+j) for j,n in enumerate([3072,512,768])]
        (x,z),mu,cov,logp = test
        for k in (1,4):
            path = root/f"{case}-{k}"
            model,meta = fit(train[0],val[0],k,11,False,path,dict(DEV,epochs=100,patience=15))
            with torch.no_grad():
                q = model(x)
                stats,_ = scores(q,z)
                origin = model(torch.zeros(1,9))
                np.savez_compressed(path.with_suffix(".npz"),x=x,z=z,true_mean=mu,true_cov=cov,
                                    true_nll=-logp,origin_mu=origin.mu,origin_L=origin.L,
                                    origin_w=origin.logw.exp(),**stats)
            row = dict(case=case,k=k,train=meta["train"],val=meta["val"],test=float(stats["nll"].mean()),
                       truth=float(-logp.mean()),mean_rmse=float(np.mean((stats["mean"]-mu.numpy())**2)**.5),
                       cov_fro=float(np.linalg.norm(stats["cov"]-cov.numpy(),axis=(1,2)).mean()),
                       seconds=meta["seconds"],epoch=meta["best_epoch"])
            row.update({key:float(a.mean()) for key,a in stats.items() if key.startswith(("coverage","joint"))})
            rows.append(row)
            print(case,k,row,flush=True)
    write_csv(root/"results.csv",rows)
