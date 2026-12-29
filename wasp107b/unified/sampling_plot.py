"""Separate actual fit, line prediction and ideal test power for one transit."""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

U = Path("work/unified")
DARK,INK,BLUE,RED,SOFT = "#142e3f","#526474","#087975","#ba482a","#e8eff1"


def read(job,name):
    return json.loads((U/job/(name+".json")).read_text())


def setup(ax,n):
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=INK,length=0,pad=6)
    ax.set_ylim(-.65,n-.35)
    ax.grid(True,axis="x",lw=.75,color=SOFT)
    ax.set_axisbelow(True)


def cost(ax):
    rows = [read(j,"scores") for j in ("uProfile","uAblate","uSingStart","uLow")]
    def minimum(key):
        return min(v["cost"] for group in rows for k,v in group.items()
                   if k.rsplit("_",1)[0]==key and v["status"]>0 and v["optimality"]<=20)
    key = "CS2+loss285"
    x = [minimum(a+key+"+noCH4")-minimum(a+key) for a in ("pSing","pMeans","poly")]
    np.testing.assert_allclose(x,[13.46,8.84,2.58],atol=.005)
    ax.barh([0,1,2],x,height=.53,color=[INK,RED,BLUE])
    ax.set_yticks([0,1,2],["Sing et al.","528 means","3,007 columns"])
    ax.set_xlim(0.,16.6)
    ax.set_xticks([0,4,8,12,16])
    for i,q in enumerate(x):
        ax.text(q+.25,i,f"{q:.2f}",color=DARK,va="center",fontsize=10)
    setup(ax,3)


def lines(ax):
    data = read("uSOlineOdds","line_scores")["uSOshape"]["lines"]
    names = ["CS2","H2S","NH3","SO2","CH4","CO","CO2def","H2O"]
    y = np.arange(len(names))
    p,v = [np.array([data[k][s] for k in names]) for s in ("expected","score")]
    ax.axhspan(3.6,4.4,color="#fdf0e6",zorder=0)
    ax.axvline(0.,color=INK,lw=.8,zorder=1)
    ax.hlines(y,p,v,lw=2.,color="#adc3c7")
    ax.plot(p,y,"o",ms=8,mec=DARK,mew=1.5,mfc="white",label="Prediction from means")
    ax.plot(v,y,"o",ms=6.5,color=BLUE,label="Measured detail")
    ax.set_yticks(y,["CS₂","H₂S","NH₃","SO₂","CH₄","CO","CO₂","H₂O"])
    ax.set_xlim(-3.5,7.7)
    for i in [4,7]:
        ax.text(v[i]+(.31 if i==7 else -.31),i,f"{v[i]:.2f}",color=BLUE,
                va="center",ha="left" if i==7 else "right",fontsize=9.5)
    ax.legend(loc="upper left",bbox_to_anchor=(-.01,1.16),frameon=False,
              handletextpad=.4,columnspacing=1.5,ncol=2,fontsize=9)
    setup(ax,len(y))


def oracle(ax):
    records = read("uFullPairs","pairs")["results"]
    labels,y0,y1 = [],[],[]
    for law in ("Transfer","Mix"):
        for m,label in (("NEMESIS","0.72"),("ATMO","0.93")):
            tab = records[law]["noCH4_fix"+m]["fitted"]["tests"]
            labels.append(law+"  ·  "+label)
            y0.append(tab["means"]["power"])
            y1.append(tab["primary"]["power"])
    y = np.arange(4)
    ax.axvline(.80,ls="--",lw=1,color=INK)
    ax.hlines(y,y0,y1,lw=2,color="#adc3c7")
    for x,c,off,ha in [(y0,RED,-.009,"right"),(y1,BLUE,.009,"left")]:
        ax.plot(x,y,"o",color=c,ms=6)
        for i,v in enumerate(x):
            ax.text(v+off,i,f"{v:.0%}",ha=ha,va="center",color=c,fontsize=9)
    ax.set_yticks(y,labels)
    ax.set_xlim(.55,.93)
    ax.set_xticks([.6,.7,.8,.9])
    ax.xaxis.set_major_formatter(PercentFormatter(1.,0))
    setup(ax,4)


def main():
    out = Path(os.environ["MCEG_RESULT"])
    plt.rcParams.update({"font.size":10,"font.family":"DejaVu Sans"})
    fig = plt.figure(figsize=(12.6,6.9))
    text = lambda x,y,s,sz=10,c=INK,w="normal":fig.text(x,y,s,fontsize=sz,color=c,fontweight=w)
    text(.046,.916,"WASP-107 b   /   What changes at native G395H sampling?",18,DARK,"bold")
    text(.046,.865,"Five transits  ·  Only the ExoSpecDB columns and their own means isolate sampling. Sing et al. is a separate reduction of the same visit.",10)
    text(.046,.782,"Methane omission at three samplings",12,DARK,"bold")
    text(.046,.737,"Increase in optimized Q   ·   Free external continua",10)
    cost(fig.add_axes([.154,.514,.305,.20]))
    text(.046,.422,"Ideal power can still improve",12,DARK,"bold")
    text(.046,.378,"Fixed methane (ppm) vs absence   ·   Size 1%   ·   Target 80%",10)
    oracle(fig.add_axes([.174,.133,.29,.219]))
    text(.545,.782,"Do the extra measurements match the lines?",12,DARK,"bold")
    lines(fig.add_axes([.598,.133,.365,.535]))
    text(.174,.064,"●  528 means",9.5,RED)
    text(.278,.064,"●  3,007 columns",9.5,BLUE)
    text(.598,.064,"Matched score in noise units   ·   Zero means no pattern",9.5)
    text(.046,.016,"Ideal power uses the same planet pair at both samplings under each noise law. The line comparison conditions on the means and uses a local fit.",9)
    fig.savefig(out.with_name("sampling.png"),dpi=165)
    out.write_text(json.dumps(dict(summary="Keep observed fit, predictive line amplitudes and ideal discrimination distinct.")))


if __name__=="__main__":
    main()
