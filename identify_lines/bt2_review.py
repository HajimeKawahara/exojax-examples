"""Compare the grid transfer and competing intensity changes on matched samples."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

E = Path("mceg/evidence")
SITE = 2.34201
METHODS = ["selected","branch","others","common","ucl","both","lower","extra","mix"]


def samples():
    for source in ["rr","dual","eso"]:
        for suffix in ([""] if source=="eso" else [76,77,78]):
            a = pd.read_csv(E/f"{source}Bt{suffix}_scores.csv")
            a = a[a.proposal.isin(METHODS)&(a.central>=2)]
            if source=="eso":
                a = a.query("method=='dual' and power==60000").copy()
                a["id"] = a.frame.astype(str)+a.component
            elif source=="rr":
                a["id"] = a.civil.astype(str)
            else:
                a = a.query("tag=='rrSlit'").copy()
                a["id"] = a.file
            key = ["target","cut","scale","id","proposal"]
            z = a.groupby(key)[["projected","change","obs","q"]].median().reset_index()
            assert (z.groupby(key[:-1]).size()==len(METHODS)).all()
            yield z.assign(source=source)


def summarize(a):
    key = ["source","target","cut","scale"]
    for group,d in a.groupby(key):
        gains = d.pivot(index="id",columns="proposal",values="projected")
        for k,z in d.groupby("proposal"):
            r = z.obs
            left = r-z.change
            yield dict(**dict(zip(key,group)),proposal=k,n=len(z),wins=(z.projected>0).sum(),
                       over_lower=(gains[k]>gains.lower).sum(),gain=z.projected.median(),
                       q=z.q.median(),center=r.median(),predicted=z.change.median(),
                       closer=(abs(left)<abs(r)).sum(),remaining=left.median())


def plot(a):
    fig,axes = plt.subplots(1,3,figsize=(10,3.6),layout="constrained",sharey=True)
    keys = ["branch","both","lower"]
    names = ["Width","Width + UCL","Intensity −8%"]
    colors = ["#157567","#274d81","#b35b24"]
    rng = np.random.default_rng(289313)
    for ax,src,title,unit in zip(axes,["rr","dual","eso"],
            ["IGRINS","IGRINS 2018","CRIRES+"],["dates","traces","traces"]):
        z = a.query("source==@src and target==@SITE and cut==.85 and scale==1")
        x = z.pivot(index="id",columns="proposal",values="change")
        r = z.groupby("id").obs.median()
        ax.set_title(f"{title}  ·  {len(r)} {unit}",fontsize=11)
        ax.axhline(0.,color=".5",lw=.7)
        for i,(v,color) in enumerate(zip([r,*[x[k] for k in keys]],["#333333",*colors])):
            ax.scatter(i+rng.uniform(-.14,.14,len(r)),v*1000,s=11,c=color,alpha=.42,edgecolors="none")
            ax.plot([i-.27,i+.27],[1000*v.median()]*2,color=color,lw=2.8)
        ax.set_xticks(range(4),["Residual",*names],rotation=27,ha="right")
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Center in normalized flux × 1000")
    fig.suptitle("2.34201 μm   |   Observed residual and predicted changes",fontsize=13)
    fig.savefig("bt2_transfer.pdf",metadata={"CreationDate":None})


if __name__=="__main__":
    a = pd.concat(samples(),ignore_index=True)
    d = pd.DataFrame(summarize(a))
    d.to_csv("bt2_transfer.csv",index=False,float_format="%.9g")
    print(d.query("target==@SITE and cut==.85 and scale==1").round(5).to_string(index=False))
    plot(a)
