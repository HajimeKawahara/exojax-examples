"""Display the CRIRES+ profile, alternatives and translated controls."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

E = Path("mceg/evidence")
INK,DUST,TEAL,GOLD = "#1c3446","#7394aa","#00716b","#bd581f"


def panel(ax,d,c):
    q = d[(d.component==c)&(abs(d.v)<=50.)]
    assert q.frame.nunique()==4
    ax.axhline(0,color=DUST,alpha=.5,lw=.9)
    b = q[q.tr>=.85]
    bins = (b.v/4).round()
    s = b.groupby(["frame",bins])[["v","residual"]].mean()
    ax.scatter(s.v,s.residual*100,color=DUST,s=10,alpha=.42,edgecolors="none",label="Frames")
    a = s.groupby(level=1).median()
    ax.scatter(a.v,a.residual*100,color=INK,s=17,zorder=5,label="Median")
    grid = np.arange(-49,50)
    for k,col,ls,title in [("updated",TEAL,"-","Six lines"),("move_pair",GOLD,"--","Main pair")]:
        f = [np.interp(grid,g.v,g[k]) for _,g in q.groupby("frame")]
        ax.plot(grid,np.median(f,axis=0)*100,color=col,lw=1.9,ls=ls,label=title)
    ax.set(xlim=(-51,51),ylim=(-5.9,7.6),xticks=range(-40,41,20),xlabel="Velocity from 2.18466 μm  (km/s)")
    ax.set_title("Luhman 16"+c,loc="left",fontweight="bold",pad=8)


def alternatives(ax):
    d = pd.read_csv(E/"esoAlt_scores.csv").query(
        "cut==.85 and method=='dual' and power==60000 and scale==1")
    t = pd.read_csv(E/"nh_shape.csv").query("cut==.85")
    z = d.groupby(["proposal","component"]).projected.median().unstack()
    z.loc["free"] = t.groupby("component").free_both.median()
    z.loc["w"] = t.groupby("component").water.median()
    rows = dict(updated="Six lines",move_pair="Main pair",move_others="Other four",
                w="Six with W2024",free="Free width & strength",half="Half strength",omit="Omit six")
    y = np.arange(len(rows))
    ax.axvline(0,color=DUST,lw=.85)
    for j,(c,color) in enumerate(zip("AB",[TEAL,GOLD])):
        ax.scatter(z.loc[list(rows),c],y+(j-.5)*.28,color=color,s=27,marker="o" if not j else "D",label=c)
    ax.set(yticks=y,yticklabels=list(rows.values()),ylim=(len(rows)-.5,-.6),xlim=(-1.5,4.2),
           xlabel="Median gain in projected objective")
    ax.set_title("Which change helps?",loc="left",fontweight="bold",pad=8)
    ax.legend(frameon=False,ncol=2,loc="lower right",handletextpad=.15,columnspacing=.6)


def offsets(ax):
    d = pd.read_csv(E/"edgeNull_paired.csv").query("cut==.85")
    assert d.offset.nunique()==len(d)==142
    ax.axhline(0,color=DUST,lw=.9,alpha=.55)
    ax.scatter(d.offset,d.gain,s=14,color=DUST,edgecolors="none")
    ax.plot([0.,0.],[d.gain_target.min(),d.gain_target.max()],lw=1.3,color=GOLD)
    ax.scatter([0],[d.gain_target.median()],s=58,marker="D",color=GOLD)
    ax.annotate("Target",(0,d.gain_target.median()),xytext=(-55,0),
                textcoords="offset points",color=GOLD,va="center",fontweight="bold")
    ax.set(xlabel="Velocity displacement  (km/s)",ylabel="Smaller of the two gains",
           xticks=[-1200,-800,-400,0,300])
    ax.set_title("142 translated controls",loc="left",fontweight="bold",pad=8)


if __name__=="__main__":
    plt.rcParams.update({"font.size":9.3,"text.color":INK,"axes.labelcolor":INK,"axes.edgecolor":DUST,
                         "xtick.color":INK,"ytick.color":INK,"axes.spines.right":False,
                         "axes.spines.top":False,"axes.titlecolor":INK,"axes.titlesize":11.5})
    fig,((a,b),(d,e)) = plt.subplots(2,2,figsize=(10.6,7.2))
    fig.subplots_adjust(left=.16,right=.98,top=.825,bottom=.157,wspace=.33,hspace=.55)
    fig.text(.033,.938,"Ammonia line positions near 2.18466 μm",fontsize=17,weight="bold")
    fig.text(.034,.90,"CRIRES+    /    2 Jan 2023 UTC    /    Four frames per component    /    R = 60,000")
    obs = pd.read_csv(E/"esoAlt_profiles.csv").query("method=='dual' and power==60000")
    for ax,c in zip([a,b],"AB"):
        panel(ax,obs,c)
    a.set_ylabel("Flux residual  (%)")
    a.legend(frameon=False,ncol=2,loc="upper right",bbox_to_anchor=(.97,.96),
             bbox_transform=fig.transFigure,columnspacing=.9,handlelength=1.7,handletextpad=.45)
    alternatives(d)
    offsets(e)
    fig.text(.034,.058,"Top   Data minus the old six-line model in 4 km/s bins. Curves show predicted changes. Other NH₃ positions are current.")
    fig.text(.034,.031,"Bottom   Positive gains favor the change. Fits use individual pixels at transmission ≥ 0.85. The translated windows overlap.")
    fig.savefig("ammonia_pair.pdf",metadata={"CreationDate":None,"ModDate":None})
