"""CO relative to CO2 under three prescribed profiles on the spent visits."""
import csv
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from co_prior import G_VIEWS, restrictions
from odds_table import read, supported, U
from refits import PUBLISHED
from sampling_plot import BLUE, DARK, INK, RED, SOFT
from strata import pattern

CODES = {"CS":"Uniform","Deep":"Deep","Upper":"Upper"}
COLORS = [INK,BLUE,RED]


def intervals():
    keep = read("uCOPriorCheck","checks")
    for tag,profile in CODES.items():
        prefix = "uInst" if tag=="CS" else "uGradient"+tag
        for seed in "AB":
            src = prefix+seed+"Ref"
            info = read(src,"reference")
            with np.load(U/src/"draws.npz") as f,np.load(U/("uLevelWeights"+tag)/"weights.npz") as w:
                p,lw = f["p"],w[src]
            np.testing.assert_allclose(p[:,6],np.log10(3.e-8))
            for name,take,_ in restrictions(p,info["model"]):
                if name not in ("base","maximum","10ub","100ub"):
                    continue
                size,_,_,flags = keep[src][name]
                assert size==take.sum()
                for j,view in enumerate(G_VIEWS):
                    key = view+"/joint" if tag=="CS" else "CO/"+view
                    k = info["labels"].index(key)
                    if name=="base":
                        assert flags[j]==supported([info[b][k]for b in ("log_z","ess","peak","error")])
                    weights = np.exp(lw[take,k]-lw[take,k].max())
                    h,c,a = p[take,3:6].T
                    for gas,x in zip(("H2O","CO2","CO","CO/CO2"),(h,c,a,a-c)):
                        q = np.quantile(x,[.16,.5,.84],method="inverted_cdf",weights=weights)
                        if gas=="CO" and name=="base" and tag!="CS":
                            prior = read("uGrad"+tag+seed,"integrals")
                            np.testing.assert_allclose(q,prior["log_CO"][j],atol=1.e-7)
                        yield dict(profile=profile,seed=seed,gas=gas,view=view,prior=name,
                                   supported=flags[j],lower=q[0],median=q[1],upper=q[2])


def plot(rows,path):
    fig,axes = plt.subplots(1,3,figsize=(13,6.7),sharex=True,sharey=True)
    fig.subplots_adjust(left=.082,right=.973,bottom=.23,top=.747,wspace=.11)
    fig.text(.044,.92,"WASP-107 b   /   Carbon oxides at the same pressure",color=DARK,
             weight="bold",size=19)
    fig.text(.044,.861,"Five visits, fixed 0.03 ppm methane.  Each column uses one G395H input.",
             color=INK,size=12)
    press = np.geomspace(1.,1000.,181)
    for ax,view,name in zip(axes,("means","native","sing"),("528 means","3,007 columns","576 Sing points")):
        ax.spines[:].set_visible(False)
        ax.set_title(name,color=DARK,weight="bold",size=13,pad=11)
        ax.set_yscale("log")
        ax.set(ylim=(1000.,1.),yticks=[1,10,100,1000],yticklabels=["1","10","100","1,000"])
        ax.tick_params(axis="both",which="both",length=0,colors=INK,pad=6)
        ax.grid(which="major",lw=.75,color=SOFT)
        ax.set_axisbelow(True)
        for j,(profile,color) in enumerate(zip(CODES.values(),COLORS)):
            pick = [r for r in rows if r["gas"]=="CO/CO2" and r["view"]==view and
                    r["prior"]=="base" and r["profile"]==profile and r["supported"]]
            label = "base" if j==0 else "CO-"+profile.lower()+"-4-30"
            curve = np.log10(pattern(press*1.e-6,label)[2])
            for r in pick:
                ax.fill_betweenx(press,r["lower"]+curve,r["upper"]+curve,color=color,alpha=.065)
                ax.plot(r["median"]+curve,press,color=color,lw=1.8,ls="-" if r["seed"]=="A" else "--")
        for label,v in PUBLISHED.items():
            ax.axvline(v[3]-v[2],color="#866691",lw=1.3,ls=":")
        ax.set_xlabel("log₁₀ (CO / CO₂)",color=DARK,labelpad=9)
    axes[0].set_ylabel("Pressure (µbar)",color=DARK,labelpad=12)
    for i,(k,col) in enumerate(zip(("Uniform CO","More CO at depth","More CO aloft"),COLORS)):
        fig.text(.044+.235*i,.125,k,color=col,weight="bold",size=11)
    fig.text(.73,.125,"Dotted lines at −1.23 and +0.63",color="#765680",size=10.5)
    fig.text(.044,.059,"Curves and bands give medians and 16th–84th percentiles in two runs.  Dotted lines use the central gas values from Sing et al.",
             color=INK,size=10.3)
    fig.savefig(path,dpi=160)
    plt.close(fig)


if __name__=="__main__":
    out = Path(os.environ["MCEG_RESULT"])
    rows = list(intervals())
    assert len(rows)==384
    with out.with_name("profiles.csv").open("w") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot(rows,out.with_name("profiles.png"))
    out.write_text(json.dumps(dict(summary="Log10 abundance intervals at the CO profile maximum. Compare fixed shapes at each pressure. Retain support failures.")))
