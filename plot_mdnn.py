"""Stage 2 report graphics from the frozen evaluation files."""
import json
from itertools import combinations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.stats import multivariate_normal, norm
import numpy as np
from mdnn import ROOT
from summarize_mdnn import MET, REF, LABEL, selected, arrays, read, BOXES

FIG=ROOT/"figures"
NAMES=list(BOXES)
COLORS=["#717789","#cf642a","#006f87"]
INK="#152c42"
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#aab7c0","axes.titleweight":"bold","text.color":INK,
                     "axes.labelcolor":INK,"pdf.fonttype":42,"legend.frameon":False})


def save(fig,key,title,sub,legend=False):
    h=fig.get_figheight()
    fig.text(.035,1-.14/h,title,fontsize=15,weight="bold",va="top")
    fig.text(.035,1-.46/h,sub,va="top",fontsize=9)
    if legend:
        handles,labels=fig.axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc="lower center",ncol=5)
    fig.tight_layout(rect=[.01,.4/h if legend else .01,.99,1-.74/h])
    for ext in ("png","pdf"):
        fig.savefig(FIG/f"{key}.{ext}",dpi=200)
    plt.close(fig)


def synthetic():
    u,v=np.meshgrid(np.linspace(-4,4,300),np.linspace(-3,4,300))
    xy=np.stack([u,v],-1)
    L=np.array([[.65,0],[.44,.45]])
    def gauss(m):
        return multivariate_normal.pdf(xy,m,L@L.T)
    for letter,case,truth in zip("ABC",["Gaussian","Bimodal","Banana"],
        [gauss([0,0]),.5*(gauss([-2,-.8])+gauss([2,.8])),
         norm.pdf(u)*norm.pdf(v,.75*(u**2-1),.32)]):
        dens=[truth]
        for k in (1,4):
            with np.load(ROOT/f"synthetic/{case}-{k}.npz") as d:
                dens.append(sum(w*multivariate_normal.pdf(xy,m[:2],(a@a.T)[:2,:2])
                     for w,m,a in zip(d["origin_w"][0],d["origin_mu"][0],d["origin_L"][0])))
        fig,axes=plt.subplots(1,3,figsize=(10.5,4.25),sharey=True)
        peak=max(a.max() for a in dens)
        for ax,p,title in zip(axes,dens,["Known density","Single Gaussian","Four components"]):
            ax.contourf(u,v,p,levels=np.linspace(0,peak,26),cmap="Blues")
            ax.contour(u,v,truth,levels=truth.max()*np.array([.1,.5]),colors="#d06324",linewidths=.95)
            ax.set(xlabel="$z_1$",title=title,aspect="equal")
        axes[0].set_ylabel("$z_2$")
        save(fig,letter+"_"+case,case+" conditional density at x = 0",
             "First two coordinates, others integrated out. Blue uses a common density scale. Orange marks 10% and 50% of the true peak.")


def curves():
    fig,axes=plt.subplots(2,3,figsize=(11,6.5))
    for ax,name in zip(axes.flat,NAMES):
        for r in selected(name,4):
            hist=read(ROOT/("checkpoints/"+r["tag"]+".csv"))
            for key,c in [("train",COLORS[2]),("val",COLORS[1])]:
                y=[float(a[key]) for a in hist]
                ax.plot(np.arange(1,len(y)+1),y,color=c,alpha=.65,lw=1)
                if key=="val":
                    ax.plot(np.argmin(y)+1,min(y),"o",ms=4,color=c)
        ax.set(title=name,xlabel="Epoch",ylabel="NLL (nats)",yscale="symlog",ylim=(None,None))
        ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    axes.flat[-1].axis("off")
    axes.flat[-1].text(.05,.8,"Four-component MDNN\n\nBlue    Training\nOrange    Validation\nDots    Best validation epochs\n\nOne trace per initialization.\nVertical scale is linear near zero\nand logarithmic above 2 nats.",va="top")
    save(fig,"D_history","Learning curves for the selected preprocessing",
         "Full-split negative log likelihood after each epoch. Traces end at early stopping or the epoch limit.")


def comparison(key,file,title,unit,ref=False):
    fig,ax=plt.subplots(figsize=(9,4.7))
    for j,k in enumerate(LABEL):
        for i,name in enumerate(NAMES):
            rows=selected(name,k)
            vals=np.array([float(r[key]) for r in rows])*(100 if unit=="%" else 1)
            x=i+(j-1)*.19
            ax.errorbar(x,vals.mean(),yerr=vals.std(ddof=1) if k else None,
                        color=COLORS[j],capsize=4,fmt="osD"[j],label=LABEL[k] if i==0 else None)
    ax.set(xticks=range(5),xticklabels=NAMES,ylabel=unit,xlim=(-.5,4.5))
    ax.grid(axis="y",alpha=.22)
    save(fig,file,title,"Compare models within a support. Bars show ±1 SD across three initializations. Constant is fitted once.",True)


def calibration():
    fig,axes=plt.subplots(2,5,figsize=(13.5,6.1),sharex=True,sharey=True)
    xx=np.array([50,80,90,95])
    for col,name in enumerate(NAMES):
        for row,key in enumerate(["coverage","joint"]):
            ax=axes[row,col]
            ax.plot([40,100],[40,100],ls=":",c="black")
            for j,k in enumerate(LABEL):
                v=100*np.array([[float(r[key+str(level)]) for level in xx] for r in selected(name,k)])
                ax.errorbar(xx,v.mean(0),yerr=v.std(0,ddof=1) if k else None,fmt=".-",
                            color=COLORS[j],label=LABEL[k],capsize=2)
            ax.set(xticks=[50,80,95],ylim=(30,102))
            if row==0:
                ax.set_title(name)
            else:
                ax.set_xlabel("Nominal %")
            if col==0:
                ax.set_ylabel(["Marginal %","Joint %"][row])
    save(fig,"F_calibration","Coverage of held-out parameters",
         "Marginals average the four coordinates. Joint regions use density ranks. Dotted lines mark nominal coverage. Bars show initialization SD.",True)


def pairs():
    fig,axes=plt.subplots(2,3,figsize=(10,7))
    name="OK"
    row=selected(name,4)[0]
    with np.load(REF/(row["tag"]+".npz")) as d:
        z=d["samples"][:,0]
    with np.load(REF/"observations.npz") as data:
        truth=np.log(data["rates"][0])
    for ax,(i,j) in zip(axes.flat,combinations(range(4),2)):
        ax.scatter(z[:,i],z[:,j],s=5,alpha=.3,color=COLORS[2],rasterized=True)
        ax.add_patch(Rectangle((-5,-5),7,7,fill=False,ec=INK,ls="--"))
        ax.scatter(truth[i],truth[j],s=110,c=COLORS[1],marker="*")
        ax.set(xlabel=f"$z_{i+1}$",ylabel=f"$z_{j+1}$")
    save(fig,"G_pairs","One reference observation under the OK model",
         "MDNN seed 11, reference 0. Points show 1,024 unconstrained draws. The dashed box is the proposal and the star marks truth.")


def estimates():
    fig,axes=plt.subplots(5,4,figsize=(11,11))
    for i,name in enumerate(NAMES):
        rows=selected(name,4)
        mean=arrays(rows,"mean").mean(0)
        actual=arrays(rows,"z")[0]
        for j,ax in enumerate(axes[i]):
            ax.scatter(actual[:,j],mean[:,j],s=7,color=COLORS[2],alpha=.55)
            bounds=BOXES[name][j]
            ax.plot(bounds,bounds,"--",lw=1,c=COLORS[1])
            if i==0:
                ax.set_title(f"$z_{j+1}$")
            if j==0:
                ax.set_ylabel(name)
    save(fig,"H_estimates","Conditional mean versus held-out parameter",
         "Horizontal axis gives the simulated log rate. Vertical axis gives the MDNN mean averaged over initializations. Dashed lines mark equality.")


def extinction():
    fig,axes=plt.subplots(1,5,figsize=(13.5,4.7))
    for ax,name in zip(axes,NAMES):
        for j,k in enumerate(LABEL):
            rows=selected(name,k,"extinction")
            labels=[]
            for i,g in enumerate(["early","later","none"]):
                group=[r for r in rows if r["group"]==g]
                n=int(group[0]["n"])
                labels.append(g+f"\n{n}")
                if n:
                    y=np.array([float(r["nll"]) for r in group])
                    ax.errorbar(i+(j-1)*.15,y.mean(),yerr=y.std(ddof=1) if k else None,
                                fmt="osD"[j],color=COLORS[j],label=LABEL[k] if i==0 else None)
        ax.set(title=name,xticks=[0,1,2],xticklabels=labels,xlim=(-.45,2.45))
    axes[0].set_ylabel("Test NLL (nats)")
    save(fig,"I_extinction","Prey extinction timing and held-out NLL",
         "Counts below each group. Early means zero at t = 0.2. Bars show initialization SD. Empty groups have no estimate. Vertical scales vary.",True)


def reference():
    fig,axes=plt.subplots(1,3,figsize=(12,4.8))
    for ax,key,title in zip(axes,["percentile","distance","outside"],
                            ["Nearest-neighbor percentile","Mean error (L2 in log rates)","Outside support (%)"]):
        for i,name in enumerate(NAMES):
            vals=arrays(selected(name,4),key,REF).mean(0)*(1 if key=="distance" else 100)
            ax.scatter(vals,i+np.linspace(-.14,.14,len(vals)),s=13,c=COLORS[2],alpha=.6)
            ax.scatter(np.median(vals),i,marker="|",c=COLORS[1],s=150)
        ax.set(yticks=range(5),yticklabels=NAMES if ax==axes[0] else [],title=title,ylim=(4.5,-.5))
    save(fig,"K_reference","Reference trajectories relative to successful training data",
         "Each dot averages the three MDNN fits for one reference. Orange marks the median. A high distance percentile indicates an atypical input.")


def benchmark():
    fig,axes=plt.subplots(1,3,figsize=(10,4.3))
    data=[json.loads((ROOT/f"benchmarks/{key}-timing.json").read_text()) for key in ("dev","paper")]
    for ax,key,title in zip(axes,["mean_s","peak_mib","fifty_hours"],
                            ["Seconds per epoch","Process peak MiB","Projected hours · 50 fits"]):
        vals=[r[key] for r in data]
        bars=ax.bar(["128","1024"],vals,color=[COLORS[2],COLORS[1]],width=.55,
                    yerr=[r["sd_s"] for r in data] if key=="mean_s" else None)
        ax.bar_label(bars,fmt="%.3g",padding=5)
        ax.set(title=title,xlabel="Hidden width",ylim=(0,max(vals)*1.3))
    save(fig,"L_benchmark","One-thread CPU benchmark on OK",
         "15 measured epochs with validation. Error bars show epoch SD. Projection assumes 1,000 epochs per fit at constant cost.")


if __name__=="__main__":
    synthetic()
    curves()
    comparison("test","E_nll","Held-out negative log likelihood","Nats per observation")
    calibration()
    pairs()
    estimates()
    extinction()
    comparison("outside","J_outside","Draws outside the original sampling box","%")
    reference()
    benchmark()
