"""Round-by-round search graphics. Reference is the independent comparison unit."""
import argparse
import csv
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from evaluate_joint_recovery import TRUTH, read_round
from run_joint_recovery import ROOT
from joint_sampling import METHODS, INITIAL

COLORS = dict(zip(METHODS,["#657684","#4776ba","#bd8321","#933880","#008075"]))
C = COLORS["KAN"]
INK = "#142d40"
RED = "#bd4625"
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#95a5b2","axes.titleweight":"bold","text.color":INK,"pdf.fonttype":42})


def save(fig,name,title,caption,handles=()):
    h = fig.get_figheight()
    fig.text(.035,1-.15/h,title,fontsize=15,fontweight="bold",va="top")
    fig.text(.035,1-.46/h,caption,fontsize=9,va="top")
    if handles:
        fig.legend(handles=handles,loc="lower center",ncol=len(handles),frameon=False,fontsize=9)
    fig.tight_layout(rect=(.015,.45/h if handles else .01,.99,1-.76/h))
    for ext in ["png","pdf"]:
        fig.savefig(folder/f"{name}.{ext}",dpi=210)
    plt.close(fig)


def matrix(m,metric):
    return np.array([[data[m,i,j,metric] for j in rounds] for i in refs])


def methods_legend():
    return [Line2D([],[],color=COLORS[m],label=m,lw=2) for m in METHODS]


def series(ax,metric,scale=1,budget=False):
    t = np.array(rounds)*(125 if budget else 1)
    for i,m in enumerate(METHODS):
        values = matrix(m,metric)*scale
        ax.errorbar(t+(i-2)*(.033 if not budget else 0),values.mean(0),
                    yerr=values.std(0,ddof=1),color=COLORS[m],capsize=3,
                    marker="os^vD"[i],ms=4,lw=1.55,elinewidth=.85)
    ax.set(xticks=t,xlabel="Search attempts" if budget else "Round")
    ax.grid(axis="y",alpha=.22)


def performance():
    for file,key,title,y in [("01_best","best","Best summary match so far","Minimum discrepancy"),
                             ("03_parameters","error","Log-rate recovery of the best match","Euclidean error")]:
        fig,ax=plt.subplots(figsize=(8.5,4.6))
        series(ax,key,budget=key=="best")
        ax.set_ylabel(y)
        save(fig,file,title,"Lower is better. Means and one SD across reference trajectories after averaging paired seeds.",methods_legend())
    fig,axes=plt.subplots(1,2,figsize=(11,4.7))
    series(axes[0],"predictive")
    axes[0].set_ylabel("Fresh discrepancy")
    for i,m in enumerate(METHODS):
        v=matrix(m,"predictive")[:,-1]
        axes[1].scatter(i+np.linspace(-.11,.11,len(v)),v,color=COLORS[m],s=26)
        axes[1].plot([i-.22,i+.22],[v.mean()]*2,c=INK,lw=2)
    axes[1].set(xticks=np.arange(5),xticklabels=METHODS,title="Final round by reference")
    save(fig,"02_predictive","Independent resimulation of the five best vectors",
         "Five fresh attempts per vector. Valid outcomes only. Left bars show reference SD. Right bars mark means.",methods_legend())
    fig,axes=plt.subplots(1,3,figsize=(11.5,4.5))
    for ax,k,title in zip(axes,["best","predictive","error"],["Best discrepancy","Fresh discrepancy","Parameter error"]):
        for i,(x,y) in enumerate(zip(matrix("MLP",k)[:,-1],matrix("KAN",k)[:,-1])):
            ax.plot([0,1],[x,y],color="#82939f",alpha=.75)
            ax.scatter([0,1],[x,y],color=[COLORS["MLP"],C],zorder=3)
            ax.text(1.06,y,str(i),va="center",fontsize=8)
        ax.set(xticks=[0,1],xticklabels=["MLP","KAN"],xlim=(-.25,1.28),title=title)
    save(fig,"04_paired","Paired architecture comparison at the final budget",
         "Each line connects the same reference averaged across seeds. A downward slope favors KAN.")
    fig,axes=plt.subplots(1,3,figsize=(12,4.6))
    for ax,k,label in zip(axes,["fail_rate","fail_rate","predictive_fail"],
                          ["Successful search (%)","Failed search (%)","Failed resimulation (%)"]):
        series(ax,k,100)
        if label.startswith("Successful"):
            ax.invert_yaxis()
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x,_:f"{100-x:g}"))
        ax.set_title(label)
    save(fig,"05_failures","Computational feasibility during search and evaluation",
         "Search rates are cumulative. Predictive failures refer to each round’s fresh attempts. Bars show reference SD.",methods_legend())


def boundaries(ax,i,j):
    lo,hi=INITIAL.bounds
    ax.add_patch(Rectangle((-6,-6),10,10,fill=False,ec=INK,lw=1))
    ax.add_patch(Rectangle((lo[i],lo[j]),hi[i]-lo[i],hi[j]-lo[j],fill=False,ec=RED,ls="--",lw=1.3))
    ax.scatter(TRUTH[i],TRUTH[j],marker="*",color="#ffbb32",edgecolors=INK,s=165,zorder=6)
    ax.set(xlim=(-6.25,4.25),ylim=(-6.25,4.25),xlabel=f"$z_{i+1}$",ylabel=f"$z_{j+1}$",aspect="equal")
    ax.spines[["bottom","left"]].set_visible(False)


def geometry(root):
    batches=[read_round(root,0,0,"KAN",j) for j in rounds]
    z=np.vstack([a["z"] for a in batches])
    d=np.concatenate([a["d"] for a in batches])
    elite=z[np.argsort(d)[:int(np.ceil(.1*np.isfinite(d).sum()))]]
    fig,axes=plt.subplots(1,len(rounds),figsize=(2.8*len(rounds),3.85))
    for j,a,ax in zip(rounds,batches,axes):
        if j>1:
            ax.scatter(*a["region"][:,:2].T,s=3,alpha=.15,c=C,lw=0)
            ax.scatter(*a["z"][100:,:2].T,marker="+",s=13,c=RED,lw=1)
        ax.scatter(*a["z"][:100 if j>1 else 125,:2].T,s=9,c=INK,alpha=.8,lw=0)
        boundaries(ax,0,1)
        ax.set_title(f"Round {j}")
    save(fig,"06_evolution","From the initial box to KAN-selected combinations",
         "Reference 0, seed 0. Dark points are initial or focused attempts, crosses are scouts, teal projects the selected candidate cloud. Star marks truth.")
    fig,axes=plt.subplots(2,3,figsize=(11.4,8.3))
    for ax,(i,j) in zip(axes.flat,combinations(range(4),2)):
        reg=batches[-1]["region"]
        ax.scatter(reg[:,i],reg[:,j],s=8,alpha=.2,c=C,lw=0)
        ax.scatter(z[:,i],z[:,j],s=6,c=INK,alpha=.42,lw=0)
        ax.scatter(elite[:,i],elite[:,j],s=16,facecolors="none",edgecolors="#c02c81",linewidths=.8)
        boundaries(ax,i,j)
    handles=[Line2D([],[],color=c,marker=m,ls=ls,label=name) for name,c,m,ls in
        [("Global box",INK,"","-"),("Initial box",RED,"","--"),("Final region",C,"o",""),
         ("Attempts",INK,".",""),("Elite","#c02c81","o",""),("Truth","#ffbb32","*","")]]
    save(fig,"07_projections","All six projections of the KAN search",
         "Reference 0, seed 0. Projections integrate over varying other coordinates. They are not fixed-coordinate slices. Elite is the best 10% of valid attempts.",handles)
    fig,axes=plt.subplots(2,2,figsize=(10,6.9))
    x=np.linspace(-6,4,201)
    for i,ax in enumerate(axes.flat):
        edge=batches[-1]["edge"][:,:,i]
        ax.plot(x,edge,color=C,alpha=.45,lw=1.1)
        ax.plot(x,edge[:,np.ptp(edge,axis=0).argmax()],color=INK,lw=2)
        ax.axvspan(*INITIAL.bounds[:,i],color="#dd9b50",alpha=.12)
        ax.set(xlabel=f"$z_{i+1}$",ylabel="Edge output")
    save(fig,"09_edges","First-layer KAN edge functions",
         "Reference 0, seed 0, final fit. All 16 edges per input before bias and tanh. Dark line has the largest range. Shading marks initial bounds.")


def scatter(root):
    fig,axes=plt.subplots(1,2,figsize=(10.4,5.7))
    for m,ax in zip(["MLP","KAN"],axes):
        for r in refs:
            for s in seeds:
                for j in rounds[1:]:
                    a=read_round(root,r,s,m,j)
                    for idx,c in [(slice(100),COLORS[m]),(slice(100,None),"#be7d26")]:
                        ax.scatter(np.expm1(a["prediction"][idx]),a["d"][idx],c=c,s=4,alpha=.22,lw=0,rasterized=True)
        lim=max(ax.get_xlim()[1],ax.get_ylim()[1])
        ax.plot([0,lim],[0,lim],"--",lw=1,c=INK)
        ax.set(title=m,xlabel="Predicted discrepancy",ylabel="Observed discrepancy",xlim=(-1,lim),ylim=(-1,lim),aspect="equal")
    save(fig,"08_predictions","Prospective discrepancy predictions",
         "All valid adaptive batches. Gold marks uniform scouts. Negative predictions are retained. Dashed lines indicate equality.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT)
    root=parser.parse_args().output
    folder=root/"figures"
    folder.mkdir(exist_ok=True)
    with (root/"references.csv").open() as f:
        data={(a["method"],int(a["ref"]),int(a["round"]),a["metric"]):float(a["mean"])
              for a in csv.DictReader(f)}
    refs=sorted({k[1] for k in data})
    rounds=sorted({k[2] for k in data})
    with (root/"runs.csv").open() as f:
        seeds=sorted({int(a["seed"]) for a in csv.DictReader(f)})
    performance()
    geometry(root)
    scatter(root)
