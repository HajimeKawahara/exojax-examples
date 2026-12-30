"""Show which GS atmospheres the two samplings select at the same priors."""
import os
from pathlib import Path
import sys

import numpy as np
from matplotlib.ticker import PercentFormatter
from scipy.special import softmax

from detail import Detail, quantiles
from figures import INK, PALETTE, plt, save
from posterior import draws
from score import table
from sensitivity import opened


def plot(*jobs):
    out = Path(os.environ["W39_JOB"])
    _,t = opened()
    detail = Detail(t)
    fig,axes = plt.subplots(2,2,figsize=(10.7,6.3),sharex="col")
    fig.subplots_adjust(left=.095,right=.97,bottom=.17,top=.78,hspace=.35,wspace=.2)
    fig.text(.035,.945,"WASP-39 b   /   Why did the CO₂ comparison change?",weight="bold",size=16)
    fig.text(.035,.89,"Posterior mass with SOSS order 1 and G395H",size=11)
    for x,label,col in zip((.53,.73),("R = 300 means","Individual columns"),PALETTE[1:]):
        fig.text(x,.89,label,color=col,size=11,weight="bold")
    rows = []
    for i,model in enumerate(("all","CO2")):
        p,base,mu,ll,_ = draws(jobs,model)
        gain = detail.log_update(t["yG"],mu[:,:len(detail.e)])
        mass = base[:,1]+ll[:,1]
        label = ("Full atmosphere","CO₂ removed")[i]
        for j,(idx,edges) in enumerate(((6,np.linspace(-8,-1,71)),(1,np.arange(600,1351,10)))):
            ax = axes[i,j]
            for name,col,lw in zip(("B","N"),PALETTE[1:],(mass,mass+gain)):
                w = softmax(lw)
                hist = np.histogram(p[:,idx],edges,weights=w)[0]
                np.testing.assert_allclose(hist.sum(),1.,atol=1.e-9,rtol=0.)
                ax.stairs(hist,edges,fill=True,color=col,alpha=.15)
                ax.stairs(hist,edges,color=col,lw=1.65)
                q = quantiles(p[:,idx],lw)
                rows.append((model,name,("log10CO","T")[j],*q))
            ax.set_title(label,loc="left",color=INK,weight="bold")
            ax.set_xlim(edges[0],edges[-1])
            ax.set_ylim(bottom=0.)
            ax.yaxis.set_major_formatter(PercentFormatter(1.,decimals=0))
            ax.grid(axis="y",lw=.55,color="#dce4e6")
    axes[1,0].set_xlabel("log₁₀ CO volume mixing ratio")
    axes[1,1].set_xlabel("Temperature (K)")
    fig.text(.035,.03,"Each step spans 0.1 dex or 10 K. The lower panels show a competing model in which CO₂ is absent by construction.",size=9)
    save(fig,out/"competition")
    table(out,"marginals.csv","model sampling parameter q16 q50 q84",rows)


if __name__=="__main__":
    plot(*sys.argv[1:])
