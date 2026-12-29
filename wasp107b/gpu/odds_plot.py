"""Evidence by reduction and the conditional posterior predictive methane check."""
import json
import os
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

from forecast import ROOT
from spectrum_plot import style, BLUE, RED, INK, GRAY, GREEN


def plot(odds,predictive):
    style()
    out = Path(os.environ["MCEG_RESULT"])
    odds = json.loads((ROOT/odds/"comparison.json").read_text())
    post = json.loads((ROOT/predictive/"predictive.json").read_text())
    center = list(odds).index("balanceAllUniform")
    fig,axes = plt.subplots(1,3,figsize=(12.5,4.9),layout="constrained",
                            gridspec_kw=dict(width_ratios=(1,1,1.35)))
    labels = ["FIREFLy","overlap","means","native","all","strictFire","strictMeans","strictNative"]
    ticks = ["FIREFLy 576","FIREFLy 528","Means 528","Columns 3,007","Columns 3,020",
             "FIREFLy 357","Means 357","Columns 2,209"]
    for i,(gas,symbol,col) in enumerate((("CO","CO",GREEN),("CH4","CH₄",RED))):
        ax = axes[i]
        y = np.arange(len(labels))
        ax.axvline(0.,color=INK,lw=1.)
        ax.axhspan(4.5,7.5,color=GRAY,alpha=.07)
        for floor,d,marker,clr in ((-12,-.12,"o",col),(-9,.12,"s",GRAY)):
            vals = np.array([[r[str(floor)]["log_bf"][gas][k] for k in labels] for r in odds.values()])
            ax.hlines(y+d,vals.min(0),vals.max(0),color=clr,lw=1.8)
            ax.scatter(vals[center],y+d,color=clr,marker=marker,s=27,label=f"Floor {floor}")
        ax.set(ylim=(7.5,-.5),yticks=y,yticklabels=ticks if not i else [],
               xlabel="Log Bayes factor (nat)")
        ax.set_title(symbol+" contribution",fontsize=11)
        if i==0:
            ax.legend(loc="lower center",bbox_to_anchor=(.5,-.3),ncol=2)
    ax = axes[2]
    keys = ["noH2O","noCO2","noCO","noCH4","noSO2","clear","color","ATMO","NEMESIS"]
    ticks = ["No H₂O","No CO₂","No CO","No CH₄","No SO₂","Clear","Cloud slope","ATMO","NEMESIS"]
    y = np.arange(len(keys))
    ax.axvline(0.,color=INK,lw=1.)
    for sample,off,mark,col,desc in (("means-12",-.14,"o",BLUE,"528 means"),("strictMeans-12",.14,"s",RED,"357 means")):
        data = [post[k][sample] for k in odds]
        z = np.array([[r["terms"][s]["z"] for s in keys] for r in data])
        q = data[center]["critical95"]
        ax.hlines(y+off,z.min(0),z.max(0),color=col,lw=1.5)
        ax.scatter(z[center],y+off,color=col,marker=mark,s=28,label=desc)
        for sign in [-1.,1.]:
            ax.axvline(sign*q,color=col,ls="--",lw=1.)
    ax.set(yticks=y,yticklabels=ticks,ylim=(len(y)-.5,-.5),
           xlabel="Predictive residual (standard deviations)")
    ax.set_title("Extra structure given the means",fontsize=11)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,-.3),ncol=2)
    fig.suptitle("WASP-107 b   /   Atmospheric uncertainty and sampling",fontsize=15,color=INK,weight="bold")
    fig.savefig(out.with_name("odds.png"))
    out.write_text(json.dumps(dict(summary="Pooled points and range over pooled and separate estimates. Dashed lines cover a scan of 15 contrasts on each mask at 95 percent.")))


if __name__=="__main__":
    plot(*sys.argv[1:])
