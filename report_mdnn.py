"""Render the numeric Stage 2 appendix directly from saved evaluations."""
from pathlib import Path
import numpy as np
from summarize_mdnn import ROOT, MET, REF, read, selected, arrays, BOXES, LABEL
from lv_mdnn import choices


def fmt(v):
    if v=="":
        return "—"
    if isinstance(v,str) and not v.replace(".","").replace("-","").isdigit():
        return v
    v=float(v)
    return f"{v:.3f}" if abs(v)>=.001 or v==0 else f"{v:.2g}"


def stat(r,key):
    s=r.get(key+"_sd","")
    return fmt(r[key])+(" ± "+fmt(s) if s!="" else "")


def table(headers,rows):
    def line(row):
        return "| "+" | ".join(map(str,row))+" |"
    return "\n".join([line(headers),line(["---"]*len(headers))]+[line(row) for row in rows])+"\n"


def appendix():
    rows=read(MET/"summary.csv")
    def standard(keys):
        return table(["Support","Model",*keys],[[r["support"],r["model"]]+[stat(r,k) for k in keys] for r in rows])
    parts=["## Numeric appendix", """Each neural entry is the arithmetic mean ± sample SD over initializations 11, 23 and 37. Single and MDNN use the selected input transform. Constant has one maximum-likelihood fit. All coverage and outside quantities are fractions. Dashes denote missing measurements. SDs that round to zero may be nonzero. NLL is in nats per four-dimensional vector. All point and interval errors are in natural log-rate units.""",
           "### Synthetic results"]
    syn=read(ROOT/"synthetic/results.csv")
    for keys in [["train","val","test","truth","mean_rmse","cov_fro","seconds","epoch"],
                 ["coverage50","coverage80","coverage90","coverage95","joint50","joint80","joint90","joint95"]]:
        parts.append(table(["Law","K",*keys],[[r["case"],r["k"]]+[fmt(r[k]) for k in keys] for r in syn]))
    parts.extend(["### Data and validation selection",
        table(["Support","Train","Val","Test","Early (all)","Duplicates","Strongest pair","r"],
              [[r[k] for k in ("support","train","val","test","early","duplicates","strongest")]+
               [fmt(r["correlation"])] for r in read(MET/"inspection.csv")]),
        table(["Support","K","Standard validation NLL","Log1p validation NLL","Chosen"],
              [[name,k,fmt(v["validation"]["standard"]),fmt(v["validation"]["log1p"]),v["selected"]]
               for name in BOXES for k,v in choices(name).items()]),
        "### Density accuracy",
        standard(["train","val","test","shuffled","gain_constant","gain_single"]),
        """Gains subtract each test NLL from the constant or the mean selected single-Gaussian NLL. The single model's own gain SD describes dispersion around its own mean. For paired inference use the contrasts below. Median and win fraction use the observation-level difference after averaging over initializations.""",
        table(["Support","Baseline","Gain","95% lower","95% upper","Median","Win fraction"],
              [[r["support"],r["baseline"]]+[fmt(r[k]) for k in ("gain","low","high","median","fraction_better")]
               for r in read(MET/"contrasts.csv")]),
        "### Point prediction by log parameter",standard([f"mae{i}" for i in range(1,5)]),
        standard([f"rmse{i}" for i in range(1,5)]),
        "### Marginal and joint calibration",standard([f"coverage{i}" for i in (50,80,90,95)]),
        standard([f"joint{i}" for i in (50,80,90,95)]),
        "### Marginal widths averaged across coordinates",standard([f"width{i}" for i in (50,80,90,95)]),
        "### Marginal detail at 90%", standard([f"coverage90_z{i}" for i in range(1,5)]),
        standard([f"width90_z{i}" for i in range(1,5)])])
    ci=[]
    for name in BOXES:
        rr=selected(name,4)
        marginal=arrays(rr,"coverage90").mean((0,2))
        joint=arrays(rr,"joint90").mean(0)
        idx=np.random.default_rng(701).integers(len(joint),size=(5000,len(joint)))
        ci.append([name]+[fmt(v) for a in (marginal,joint)
                         for v in np.quantile(a[idx].mean(1),[.025,.975])])
    parts.extend(["### MDNN test-row bootstrap at 90%",table(["Support","Marginal low","Marginal high",
                  "Joint low","Joint high"],ci),"### Computational cost and component use",
        """seconds is elapsed fit time. us is mean microseconds per observation for a batched CPU forward pass, excluding sampling. peak_mib is peak process RSS to date and includes runtime overhead. The constant model uses 14 fitted parameters and has no neural weights. Its memory observation is the evaluator process peak. min_diag is the smallest test Cholesky diagonal in original units. min_utilization is the least average test weight within a fit. Component indices can permute between fits. Individual weights are in the per-fit CSVs.""",
        standard(["seconds","us","params","peak_mib"]),standard(["outside","min_diag","min_utilization"]),
        "### Extinction strata",
        table(["Support","Model","Group","n","NLL","MAE","Joint 90%"],
              [[r[k] for k in ("support","model","group","n")]+[stat(r,k) for k in ("nll","mae","joint90")]
               for r in read(MET/"subgroups.csv")]),
        "### Reference diagnostics",
        """ref_distance averages Euclidean error of the estimated conditional mean, ref_out is the fraction of samples outside the box and ref_nn95 counts unusually distant inputs among 20. predictive_valid is the count of valid predictive simulations out of five per fit. The following table pools valid predictive discrepancies within a model family. Its denominators include repeated reference observations and are too small for comparative inference.""",
        standard(["ref_distance","ref_out","ref_nn95","predictive_valid"])])
    stats=[]
    for name in BOXES:
        for k,label in LABEL.items():
            rr=selected(name,k)
            d=arrays(rr,"mean",REF).mean((0,1))
            vals=np.concatenate([np.load(REF/(r["tag"]+"-predictive.npz"))["discrepancy"] for r in rr])
            stats.append([name,label,*map(fmt,d),f"{np.isfinite(vals).sum()}/{len(vals)}",
                          fmt(np.nanmedian(vals)) if np.isfinite(vals).any() else "—"])
    parts.append(table(["Support","Model","Mean z1","Mean z2","Mean z3","Mean z4","Valid","Median discrepancy"],stats))
    parts.append("""Every per-coordinate width and coverage at all levels is in [summary.csv](metrics/summary.csv). The five models-*.csv tables include all 65 fits including alternate transforms. Per-fit reference NPZ files store means, covariance matrices, samples, intervals in level × lower/upper × observation × coordinate order, nearest-neighbor distances, percentiles and out-of-box frequencies. Each predictive file includes every attempt and its outcome.""")
    return "\n\n".join(parts)


if __name__=="__main__":
    text=(ROOT/"narrative.md").read_text() if (ROOT/"narrative.md").exists() else "# Stage 2 replication"
    (ROOT/"REPORT.md").write_text(text+"\n\n"+appendix()+"\n")
