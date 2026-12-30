"""Display edge dependence of the GS log odds after the sampling check."""
import csv
import os
from pathlib import Path
import sys

import numpy as np

from figures import GASES, INK, TEX, plt, save
from run import WORK


def resolution(first,second,out):
    with (WORK/first/"resolution.csv").open() as a, (WORK/second/"resolution.csv").open() as b:
        rows = [r for r in csv.DictReader(a) if r["gas"] not in ("H2O","CO2")]
        rows += list(csv.DictReader(b))
    fig,axes = plt.subplots(3,1,figsize=(9.4,7.45),sharex=True,gridspec_kw={"height_ratios":[1.35,1,1]})
    fig.subplots_adjust(left=.10,right=.96,top=.85,bottom=.16,hspace=.19)
    fig.text(.045,.945,"WASP-39 b   /   How much does the choice of bins matter?",weight="bold",size=15)
    fig.text(.045,.898,"G395H with SOSS order 1. Each point compares individual columns with one binning of the same data.",size=10)
    for i,(ax,col) in enumerate(zip((axes[0],axes[0],axes[1],axes[2],axes[2]),
                                    ("#007e80","#bb5614",INK,"#8c4e89","#497a30"))):
        series = [r for r in rows if r["gas"]==GASES[i]]
        assert all(r["stable"]=="True" for r in series)
        x = np.array([float(r["R"]) for r in series]).reshape(-1,4)[:,0]
        y = np.array([float(r["update"]) for r in series]).reshape(-1,4)
        ax.plot(x,np.median(y,axis=1),color=col,label=TEX[i],lw=1.6)
        ax.plot(x,y,"o",color=col,alpha=.72,ms=3.6)
    for ax in axes:
        ax.axhline(0,color="#9aa9b3",lw=1,zorder=-1)
        ax.set_xscale("log")
        ax.set_ylabel("Δ ln K")
        ax.grid(axis="x",color="#dce4e6",lw=.6)
        ax.legend(loc="upper right",frameon=False,ncol=2)
    axes[-1].set_xticks(x,[f"{int(z):,}" for z in x])
    axes[-1].set_xlabel("Nominal resolving power of the bins")
    fig.text(.045,.049,"Four starting positions per width. Lines show medians. At R = 10,000 each column occupies its own bin.",size=9)
    fig.text(.045,.023,"H₂O and CO₂ use the follow-up integrations. The spread across bin edges measures sensitivity to binning.",size=9)
    save(fig,out/"resolution")


if __name__=="__main__":
    resolution(*sys.argv[1:],Path(os.environ["W39_JOB"]))
