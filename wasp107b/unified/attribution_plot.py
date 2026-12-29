"""Which molecule drives a repeat test? Compare the same weights and new designs."""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, NullLocator
import numpy as np
from scipy.stats import norm

from sampling_plot import BLUE, RED, INK, DARK, SOFT, setup, read


def remove(ax,a,b):
    labels,values = [],[]
    for row,target in [(b,"four"),(a,"three")]:
        for key,title in [("G395H-away"+("3" if target=="three" else "4")+"/Transfer-full","Outside"),
                          ("G395H-"+target+"/Transfer-full","Region"),
                          ("native/Mix-full","All")]:
            x = row["original"][key]
            labels.append(title)
            values.append((x["quiet"],x["suppressed"]))
    y = np.r_[0.,1.,2.,4.,5.,6.]
    u,v = np.asarray(values).T
    ax.axvline(0,color=INK,lw=.9)
    ax.hlines(y,u,v,lw=2,color="#adc3c7")
    ax.plot(u,y,"o",ms=7,mec=DARK,mew=1.5,mfc="white",label="Original")
    ax.plot(v,y,"o",ms=5.5,color=RED,label="Absorption off")
    for i in [0,1,2,4,5]:
        ax.text(u[i]+.10,y[i],f"{u[i]:.2f}",fontsize=9,color=DARK,va="center")
    for i in [0,2,5]:
        ax.text(v[i]-.08,y[i]-.27,f"{v[i]:.2f}" if i!=5 else f"{v[i]:.3f}",ha="right",
                fontsize=9,color=RED,va="center")
    ax.set_xlim(-.52,3.18)
    ax.set_xticks([0,1,2,3])
    ax.set_yticks(y,labels)
    setup(ax,7)
    ax.legend(loc="upper left",bbox_to_anchor=(-.08,1.205),frameon=False,
              handletextpad=.5,columnspacing=1.4,ncol=2,fontsize=9)


def recovery(ax,row,limit,ticks,other="MIRI"):
    n = np.arange(1,limit+1)
    for k,c in [(other,INK),("means",RED),("native",BLUE)]:
        q = row["tests"][k+"/Transfer-full"]
        z = q["lower"]/max(q["sd"].values())
        t = q["worst"]
        p = norm.cdf(np.sqrt(n)*z-norm.isf(.01))
        first = np.where(p>=.81)[0][0]
        assert first+1==t["n"]
        np.testing.assert_allclose(p[first],t["nominal"],atol=1.e-8)
        ax.plot(n,p,color=c,lw=1.8,marker="o",markevery=[first],ms=5)
    ax.set_xscale("log")
    ax.axhline(.8,color=INK,ls="--",lw=.9,zorder=0)
    ax.set_xlim(1,limit)
    ax.set_ylim(0,1.043)
    ax.set_xticks(ticks,list(map(str,ticks)))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([.2,.5,.8])
    ax.yaxis.set_major_formatter(PercentFormatter(1.,0))
    ax.grid(axis="x",color=SOFT)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=5,labelsize=8,colors=INK)


def main():
    out = Path(os.environ["MCEG_RESULT"])
    a,b,z = [read(j,"plans") for j in ("uKnockCH","uKnockCS","uKnockZero")]
    plt.rcParams.update({"font.size":10,"font.family":"DejaVu Sans"})
    fig = plt.figure(figsize=(12.6,7.6))
    text = lambda x,y,s,sz=10,c=INK,w="normal":fig.text(x,y,s,fontsize=sz,color=c,fontweight=w)
    text(.044,.924,"WASP-107 b   /   Would a repeat test identify the right molecule?",17,DARK,"bold")
    text(.044,.875,"These are forecasts for candidate atmospheres. The left test keeps the observing statistic fixed. The right tests vary the other gases.",10)
    text(.044,.80,"Suppress one absorber",12,DARK,"bold")
    text(.044,.756,"G395H separation in noise units   ·   Quiet star",10)
    remove(fig.add_axes([.135,.189,.343,.46]),a,b)
    text(.044,.666,"CH₄    3.05–3.55 µm",10,DARK,"bold")
    text(.044,.418,"CS₂    4.52–4.82 µm",10,DARK,"bold")
    text(.044,.112,"The CS₂ test keeps part of its separation without CS₂.",10,DARK)
    text(.044,.075,"The CH₄ test loses nearly all of it.",10,DARK)
    text(.535,.80,"Power with the same backgrounds on both sides",12,DARK,"bold")
    text(.535,.754,"●  3,007 columns",9.5,BLUE)
    text(.675,.754,"●  528 means",9.5,RED)
    text(.8,.754,"●  Other instrument",9.5,INK)
    for row,y,s,other,n,ticks in [(a,.568,"CH₄   0.72 or 0.93 ppm vs absent","F322W2",22,[1,2,3,5,10,15,20]),
                               (z,.353,"CS₂   1 ppm vs absent","MIRI",22,[1,2,3,5,10,15,20]),
                               (b,.138,"CS₂   1 ppm vs 0.1 ppm","MIRI",85,[1,2,5,10,20,40,70])]:
        text(.535,y+.119,s+"   ·   "+other,9.5,DARK,"bold")
        recovery(fig.add_axes([.584,y,.365,.105]),row,n,ticks,other)
    text(.536,.075,"Independent visits   ·   Dots mark first power ≥81% at size 1%",9.5)
    text(.044,.019,"Ranges are tested separately. Forecasts allow changing stellar surfaces on a finite set of planetary backgrounds. Repeated visits assume stable noise.",9)
    fig.savefig(out.with_name("attribution.png"),dpi=155)
    out.write_text(json.dumps(dict(summary="Opacity controls at fixed composition and power of separate repeat tests on crossed backgrounds.")))


if __name__=="__main__":
    main()
