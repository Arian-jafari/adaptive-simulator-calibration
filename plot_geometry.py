"""Scientific plots of common-history proposals and fresh simulator outcomes."""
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
from geometry_ablation import ROOT, METHODS, tag
from joint_sampling import INITIAL
from lotka_volterra import RATES
from lv_dataset import load

COLORS = ["#007b75","#b35d16","#517fc2","#8257a3","#576371"]
INK = "#263b4c"
PAIRS = list(combinations(range(4),2))
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
    "text.color":INK,"axes.labelcolor":INK,"pdf.fonttype":42})


def save(fig,folder,file,title,sub,legend=None):
    h = fig.get_figheight()
    fig.text(.025,1-.16/h,title,fontsize=15,weight="bold",va="top")
    fig.text(.025,1-.47/h,sub,fontsize=9,va="top")
    if legend:
        fig.legend(handles=legend,loc="lower center",ncol=min(3 if fig.get_figwidth()<9 else 5,len(legend)),frameon=False)
    fig.tight_layout(rect=(.01,.73/h if legend and fig.get_figwidth()<9 else (.55/h if legend else .02),.99,1-.75/h))
    for ext in ("png","pdf"):
        fig.savefig(folder/f"{file}.{ext}",dpi=200)
    plt.close(fig)


def handles():
    return [Line2D([],[],c=c,marker="o",ls="",label=m) for m,c in zip(METHODS,COLORS)]


def bounds(ax,i,j):
    lo,hi = INITIAL.bounds
    ax.add_patch(Rectangle((-6,-6),10,10,fill=False,ec=INK,lw=.8))
    ax.add_patch(Rectangle((lo[i],lo[j]),hi[i]-lo[i],hi[j]-lo[j],
                           fill=False,ec="#cc442f",ls="--",lw=1))
    truth = np.log(RATES)
    ax.scatter(truth[i],truth[j],marker="*",c="#ffbc35",edgecolors=INK,s=65,zorder=6)
    ax.set(xlim=(-6.3,4.3),ylim=(-6.3,4.3),aspect="equal",
           xticks=[-6,-1,4],yticks=[-6,-1,4])


def projections(root,folder):
    a=load(root/"batches"/(tag((0,0,4,"KAN"))+".npz"))
    fig,axes=plt.subplots(5,6,figsize=(14,11),sharex=True,sharey=True)
    for k,row in enumerate(axes):
        for ax,(i,j) in zip(row,PAIRS):
            z,ok=a["z"][k],a["success"][k]
            ax.scatter(z[ok,i],z[ok,j],s=9,c=COLORS[k],alpha=.75,lw=0)
            ax.scatter(z[~ok,i],z[~ok,j],s=15,c="#d6452f",marker="x")
            bounds(ax,i,j)
            if k==0: ax.set_title(f"$z_{i+1},z_{j+1}$")
        row[0].set_ylabel(METHODS[k])
    save(fig,folder,"01_projections","Five proposals from the same training history",
         "Reference 0, seed 0, KAN history through round 4. Red crosses mark failures. Dashed box is initial support. Star is truth.")
    for k,file in [(1,"02_independent"),(2,"03_rectangle"),(3,"04_gaussian")]:
        fig,axes=plt.subplots(2,3,figsize=(10,7.6))
        for ax,(i,j) in zip(axes.flat,PAIRS):
            ax.scatter(a["region"][:,i],a["region"][:,j],s=6,c=COLORS[0],alpha=.12,lw=0)
            for m in (0,k):
                z=a["z"][m]
                ax.scatter(z[:,i],z[:,j],s=11,facecolors="none",edgecolors=COLORS[m],alpha=.8,lw=.7)
            if k==2:
                lo,hi=a["rectangle_lo"],a["rectangle_hi"]
                ax.add_patch(Rectangle((lo[i],lo[j]),hi[i]-lo[i],hi[j]-lo[j],fill=False,ec=COLORS[k],lw=1.5))
            bounds(ax,i,j)
            ax.set(xlabel=f"$z_{i+1}$",ylabel=f"$z_{j+1}$")
        save(fig,folder,file,f"KAN Joint and {METHODS[k]}",
             "Same reference 0, seed 0, KAN history through round 4. Shaded points are the 1,000 selected candidates. Circles show attempts.",
             [handles()[0],handles()[k]])


def metrics(root,folder):
    with (root/"references.csv").open() as f:
        rows=list(csv.DictReader(f))
    panels=[("05_discrepancy",["mean","median","best","top10"],
              ["Mean","Median","Best","Top 10"],"Fresh predictive discrepancy of proposals",1.),
             ("06_failure",["failure"],["Failure rate (%)"],"Simulation failures",100.),
             ("07_improvement",["improve_best","improve_top10"],
              ["Beat previous best (%)","Beat previous top-10 mean (%)"],"Probability of improving the saved history",100.)]
    for file,keys,labels,title,scale in panels:
        fig,axes=plt.subplots(1,len(keys),figsize=(max(7,3.8*len(keys)),4.8),squeeze=False)
        for ax,key,label in zip(axes.flat,keys,labels):
            for i,m in enumerate(METHODS):
                v=scale*np.array([float(r[key]) for r in rows if r["strategy"]==m])
                ax.scatter(i+np.linspace(-.11,.11,len(v)),v,c=COLORS[i],s=23,alpha=.7)
                ax.errorbar(i,v.mean(),yerr=v.std(ddof=1),fmt="D",c=COLORS[i],capsize=4,lw=1.4)
            ax.set(xticks=range(5),xticklabels=["Joint","Indep.","Box","Gauss.","MLP"],title=label)
            ax.grid(axis="y",alpha=.2)
            ax.set_ylim(bottom=0)
        save(fig,folder,file,title,"Points are five reference means across histories. Diamonds and bars show mean ± one reference SD.",
             handles())


def correlations(root,folder):
    with (root/"geometry.csv").open() as f:
        rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(2,3,figsize=(9,6.8))
    for row,prefix in enumerate(("pearson","spearman")):
        for col,name in enumerate(("Selected KAN","Permuted pool","Selected MLP")):
            matrix=np.eye(4)
            group=[r for r in rows if r["strategy"]==name]
            for i,j in PAIRS:
                matrix[i,j]=matrix[j,i]=np.mean([float(r[f"{prefix}_{i+1}{j+1}"]) for r in group])
            ax=axes[row,col]
            im=ax.imshow(matrix,vmin=-1,vmax=1,cmap="RdBu_r")
            for i in range(4):
                for j in range(4):
                    ax.text(j,i,f"{matrix[i,j]:.2f}",ha="center",va="center",
                            color="white" if abs(matrix[i,j])>.65 else INK)
            ax.set(xticks=range(4),yticks=range(4),xticklabels=range(1,5),yticklabels=range(1,5),
                   title=name if row==0 else "")
            if col==0:ax.set_ylabel(prefix.capitalize())
    save(fig,folder,"08_correlations","Pair correlations of the selected candidate clouds",
         "Signed correlations averaged across histories. Each permuted cloud has exactly the same four empirical marginals as its KAN cloud.")


def rounds(root,folder):
    fig,axes=plt.subplots(2,4,figsize=(11.5,6.4),sharex=True,sharey=True)
    for row,origin in enumerate(("KAN","MLP")):
        for j in range(1,5):
            ax=axes[row,j-1]
            a=load(root/"batches"/(tag((0,0,j,origin if j>1 else "Shared"))+".npz"))
            ax.scatter(*a["region"][:,:2].T,s=5,c=COLORS[0],alpha=.18,lw=0)
            for k in (0,1,4):
                ax.scatter(*a["z"][k,:,:2].T,s=9,c=COLORS[k],alpha=.65,lw=0)
            bounds(ax,0,1)
            if row==0:ax.set_title(f"After round {j}")
            if j==1:ax.set_ylabel(origin+" history")
            if row==1:ax.set_xlabel("$z_1$")
    save(fig,folder,"09_round_geometry","Geometry across saved sequential histories",
         "Reference 0, seed 0. First-round history is shared. Each panel represents a separate one-step decision from frozen data.",
         [handles()[0],handles()[1],handles()[4]])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT)
    root=parser.parse_args().output
    folder=root/"figures"
    folder.mkdir(exist_ok=True)
    projections(root,folder)
    metrics(root,folder)
    correlations(root,folder)
    rounds(root,folder)
