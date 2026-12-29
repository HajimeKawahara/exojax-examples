"""Show what changes the methane odds and the conditional abundance."""
import json
import os
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from sampling_plot import BLUE, DARK, INK, RED, read, setup


def steps(ax,data):
    order = ["extend","response","covariance","depth","bin"]
    labels = ["Add 48 points","Change response","Change covariance","Change depths","Bin columns"]
    for i,k in enumerate(order):
        t = data["effects"][k]
        assert t["stable"] and all(z["stable"] for z in t["orders"])
        x = t["pooled"]
        a,b = np.percentile([z["pooled"] for z in t["orders"]],[0,100])
        col = BLUE if x>.3 else RED if x<-.3 else INK
        ax.barh(i,x,color=col,height=.48,alpha=.28)
        ax.hlines(i,a,b,lw=1.6,color=col)
        ax.vlines([a,b],i-.115,i+.115,lw=1.4,color=col)
        ax.plot(x,i,"o",ms=6,color=col)
        ax.text(b+.12,i,f"{x:+.2f}".replace("-","−"),va="center",color=col,weight="bold")
    ax.set(yticks=range(5),yticklabels=labels,xlim=(-1.47,4.78),xticks=range(-1,5))
    ax.axvline(0.,color=INK,lw=.75)
    ax.set_xlabel("Change in methane log factor (nat)",color=INK,labelpad=9)
    setup(ax,5)


def probability(ax,records):
    for i,k in enumerate(["510","480","all"]):
        for j,job in enumerate(["uCommonGasCRef","uCommonGasDRef"]):
            t = records[job][k]
            assert all(t["supported"])
            a,b = np.array(t["params"])[[0,-1],1]
            y = i+.16-.32*j
            c = BLUE if b>a else RED
            ax.hlines(y,a,b,lw=2,color=c)
            ax.plot(a,y,"o",ms=7,mec=c,mfc="white",mew=1.8)
            ax.plot(b,y,"o",ms=7,color=c)
            ax.text(.225,y,"CD"[j],va="center",color=INK,fontsize=9)
            for x,sgn in [(min(a,b),-1.),(max(a,b),1.)]:
                ax.text(x+sgn*.013,y,f"{x:.1%}",va="center",
                        ha="right" if sgn<0 else "left",color=c,fontsize=9)
    ax.set(xlim=(.21,.737),yticks=range(3),yticklabels=["510 K","480 K","Full grid"],
           xticks=[.3,.4,.5,.6,.7])
    ax.xaxis.set_major_formatter(PercentFormatter(1.,0))
    ax.set_xlabel("Probability of more than 1 ppm CH₄",color=INK,labelpad=9)
    setup(ax,3)


def main():
    out = Path(os.environ["MCEG_RESULT"])
    d = read("uFullPath","path")
    assert not d["direct"]["stable"]
    r = read("uTwoEnds","ends")["records"]
    fig = plt.figure(figsize=(12.8,6.1))
    text = lambda x,y,s,sz=10,c=INK,w="normal":fig.text(x,y,s,color=c,fontsize=sz,weight=w)
    text(.045,.91,"WASP-107 b   /   What changes between native G395H and Sing et al.?",17,DARK,"bold")
    text(.045,.847,"One transit   ·   The other four visits stay in the fit   ·   The atmospheric model and the Edge error law stay fixed",10.5)
    text(.045,.746,"Why does the methane preference rise?",12,DARK,"bold")
    text(.045,.693,"Average across the six orders of the three middle steps",10)
    steps(fig.add_axes([.17,.257,.314,.395]),d)
    text(.543,.746,"What happens within the methane model?",12,DARK,"bold")
    text(.543,.693,"○  Sing on 528 common centers       ●  Sing on all 576",10)
    probability(fig.add_axes([.617,.257,.342,.395]),r)
    text(.045,.101,"Left   ·   Whiskers span the six orders on the same runs. The direct comparison across all eligible runs spans +4.24 to +5.13 nat and fails the numerical criterion.",9)
    text(.045,.050,"Right   ·   C and D are independent integrations. The extra 48 points shift weight toward cooler atmospheres, raising the probability on the full temperature grid.",9)
    fig.savefig(out.with_name("ends.png"),dpi=165)
    plt.close(fig)
    out.write_text(json.dumps(dict(summary="Separate methane model support from the probability of a high abundance conditional on methane.")))


if __name__=="__main__":
    main()
