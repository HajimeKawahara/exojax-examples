"""Show native old CRIRES gains for the reserved sample and two line profiles."""

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

from crires_summary import E,PRIMARY

INK,FADE,GOOD,BAD = "#183345","#516774","#007E74","#B35023"
CM = LinearSegmentedColormap.from_list("gain",[BAD,"#F5F4EE",GOOD])


def heat(fig):
    z = pd.read_csv(E/"classic_days.csv").query(
        "source=='heldNative' and baseline=='native' and cut==.85")
    d = z.pivot(index=["target","component"],columns="visit",values="gain")
    labels = ["2.29338   CO mixing","2.29393   CO mixing","2.303749  Linked level",
              "2.32248   Linked level","2.32392   Water width","2.34201   Water width",
              "2.34465   Water width"]
    cmap = CM.copy()
    cmap.set_bad("#D5DDE1")
    for j,(c,title) in enumerate([("A","Luhman 16 A"),("B","Luhman 16 B"),("ratio","A / B flux ratio")]):
        a = d.xs(c,level="component").reindex(index=list(PRIMARY))
        ax = fig.add_axes([.235+.252*j,.562,.208,.232])
        img = ax.imshow(a,cmap=cmap,vmin=-1.,vmax=1.,aspect="auto",interpolation="nearest")
        ax.set_title(title,weight="bold",pad=10)
        ax.set_xticks(range(len(a.columns)),[v[5:].replace("-","/") for v in a.columns],
                      rotation=90,fontsize=7.5)
        ax.set_yticks(range(len(a)),labels if j==0 else [])
        ax.tick_params(axis="both",length=0,pad=5)
        for i,(_,r) in enumerate(a.iterrows()):
            ax.text(len(r)-.12,i,f"{(r>0).sum()}/{r.count()}",va="center",fontsize=8.5,color=INK)
        ax.set_xticks(np.arange(-.5,len(a.columns)),minor=True)
        ax.set_yticks(np.arange(-.5,len(a)),minor=True)
        ax.grid(which="minor",color="white",linewidth=1.)
        ax.tick_params(which="minor",length=0)
        ax.axvline(1.5,lw=1.4,color=INK,alpha=.6)
        for edge in ax.spines.values():
            edge.set_visible(False)
    bar = fig.colorbar(img,cax=fig.add_axes([.236,.466,.236,.009]),orientation="horizontal",
                       ticks=[-1,0,1],extend="both")
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2)
    fig.text(.51,.462,"Median projected gain per night. Grey cells lack a usable core.",fontsize=9)


def profiles(fig):
    a = pd.read_csv(E/"heldNative_profiles.csv").query("tr>=.85 and abs(v)<=50").copy()
    a["bin"] = 4*np.rint(a.v/4)
    for j,(t,c) in enumerate([(2.32248,"A"),(2.32248,"B"),(2.29338,"A"),(2.29338,"B")]):
        k = PRIMARY[t]
        ax = fig.add_axes([.082+.231*j,.127,.198,.208])
        d = a[(a.target==t)&(a.component==c)].groupby(["visit","bin"])[["residual",k]].median()
        g = (d*100.).groupby("bin")
        b = g.median()
        b = b[g.residual.count()>=3]
        ax.axhline(0,color=FADE,lw=.6)
        ax.axvline(0,color=FADE,lw=.6,ls=":")
        ax.fill_between(b.index,g.residual.quantile(.25).loc[b.index],g.residual.quantile(.75).loc[b.index],
                        color="#D8E2E8")
        ax.plot(b.index,b.residual,"o-",color=INK,ms=2.4,lw=1.2)
        ax.plot(b.index,b[k],color=GOOD,lw=2.)
        ax.set_title(f"{t:.5f} µm     {c}",weight="bold",fontsize=10,pad=8)
        ax.set(xlim=(-51,51),xticks=[-40,-20,0,20,40])
        ax.margins(y=.1)
        if j==0:
            ax.set_ylabel("Flux difference (%)")

    fig.text(.52,.081,"Rest-frame velocity (km/s)",ha="center",fontsize=10)


if __name__=="__main__":
    plt.rcParams.update({"font.size":9,"axes.spines.right":False,"axes.spines.top":False,
        "axes.edgecolor":"#ADBAC2","xtick.color":FADE,"ytick.color":FADE,"text.color":INK,
        "axes.labelcolor":INK,"axes.titlecolor":INK,"pdf.fonttype":42})
    fig = plt.figure(figsize=(11.6,9.1))
    fig.text(.067,.939,"K-band line tests on 80 of 82 reserved CRIRES exposures",fontsize=19,weight="bold")
    fig.text(.067,.906,"Two nights in 2013 and nine in 2014     /     Transmission ≥ 0.85 in at least two core pixels"
             "     /     One vote per night",color=FADE,fontsize=10)
    fig.text(.067,.854,"1   Does the fixed change improve the profile?",weight="bold",fontsize=12)
    fig.text(.936,.852,"Counts give improved / usable nights",ha="right",color=FADE)
    heat(fig)
    fig.text(.067,.389,"2   What changes at the line center?",weight="bold",fontsize=12)
    fig.text(.54,.39,"Observed residual and middle 50% of nights",color=INK,fontsize=9)
    fig.text(.935,.39,"Model change",color=GOOD,ha="right",weight="bold",fontsize=9)
    profiles(fig)
    fig.text(.067,.031,"Flux profiles show visit medians in 4 km/s bins before local projection. The scores above "
             "allow for continuum, velocity and blend errors. The three views share exposures.",fontsize=8.5,color=FADE)
    fig.savefig("classic_lines.pdf",metadata={"CreationDate":None})
    plt.close(fig)
