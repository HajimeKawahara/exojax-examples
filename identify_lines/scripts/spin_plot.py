"""Show the resolved H blend, the K prediction and the line-spacing check."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

E = Path("mceg/evidence")
C = 299792.458
BLUE,ORANGE,DARK,GRAY = "#006e81","#c25421","#172f46","#a3afba"
H,K = 1.78675,2.05458


def points(ax,x,y,clear):
    for sel,color,size in [(~clear,GRAY,11),(clear,DARK,15)]:
        ax.scatter(x[sel],y[sel],s=size,c=color,zorder=4,linewidths=0)


def trace(ax,x,y,color,style):
    # Break the trace at gaps in the extraction.
    for ids in np.split(np.arange(len(x)),np.flatnonzero(np.diff(x)>3.)+1):
        ax.plot(x[ids],y[ids],style,lw=1.9,c=color)


def plot():
    lines = pd.read_csv(E/"neighbor_lines.csv")
    para,ortho = lines[lines.target==H].itertuples()
    assert para.u==289313 and ortho.u==295334
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.edgecolor":GRAY,"axes.titlecolor":DARK,"text.color":DARK})
    fig,axes = plt.subplots(2,2,figsize=(11.8,7.7))
    fig.subplots_adjust(top=.835,bottom=.115,left=.08,right=.97,hspace=.52,wspace=.39)
    fig.text(.08,.948,"An astronomical check of the water level 289313",fontsize=18,weight="bold")
    fig.text(.08,.900,"CRIRES+ at 1.78675 µm     •     Dark points have transmission above 90%. "
             "Both model curves include the terrestrial spectrum.",fontsize=10)
    for ax,source,star in zip(axes[0],["stellarExtra","stellarOther"],["PM J23261+1700","TOI-674"]):
        d = pd.read_csv(E/f"{source}_samples.csv")
        d = d[(d.star==star)&(d.target==H)&(d.v.between(-31,23))]
        assert d.filename.nunique()==1 and d.v.is_monotonic_increasing
        ax.set_title(star,loc="left",weight="bold")
        for nu,col,tag in [(ortho.proposed,GRAY,"ortho"),(para.proposed,BLUE,"para · W2024"),
                            (para.nu,ORANGE,"para · old")]:
            x = C*np.log(1.e4/nu/H)
            ax.axvline(x,c=col,lw=.9,alpha=.6)
            ax.text(x,.925,tag,color=col if col!=GRAY else DARK,ha="center",fontsize=9,
                    transform=ax.get_xaxis_transform())
        trace(ax,d.v.values,d.model.values,ORANGE,"--")
        trace(ax,d.v.values,(d.model+d.change).values,BLUE,"-")
        points(ax,d.v,d.flux,d.trans>.9)
        ax.set(xlim=(-31,23),xlabel="Velocity relative to window center (km/s)",ylabel="Relative flux")
        ax.set_ylim(top=ax.get_ylim()[1]+.10)
    ax = axes[1,0]
    ax.set_title("Luhman 16AB   /   K prediction at 2.05458 µm",loc="left",weight="bold")
    data = pd.read_csv(E/"pinSpin_samples.csv")
    for c,y in [("A",.18),("B",0.)]:
        d = data[(data.component==c)&(data.target==K)]
        assert (d.trans>=.85).sum()==6
        ax.axhline(y,c=GRAY,lw=.75)
        points(ax,d.v,d.residual+y,d.trans>=.85)
        trace(ax,d.v.values,d.endpoints.values+y,BLUE,"-")
        ax.text(-48,y+.042,c,weight="bold")
    ax.set(xlim=(-51,51),xlabel="Velocity relative to window center (km/s)",ylabel="Data − atlas  (A shifted up by 0.18)")
    ax.text(.01,-.29,"Six dark points per component pass 85% transmission.",transform=ax.transAxes,fontsize=9)
    ax = axes[1,1]
    ax.set_title("Para position from the H line spacing",loc="left",weight="bold")
    d = pd.read_csv(E/"separation.csv")
    ref = d[(d.u!=289313)&d.good&(d["mode"]=="separate")].delta
    assert len(ref)==100
    z = d[(d.u==289313)&(d["mode"]=="separate")]
    assert z.good.sum()==5 and len(z)==8
    s = ref.std()
    ax.axvspan(-s,s,color="#e9f0f3")
    ax.axvline(0.,c=BLUE,lw=1.8)
    ax.axvline(para.reference_only-para.proposed,c=ORANGE,ls=":",lw=1.8)
    y = np.arange(len(z))
    ax.scatter(z.delta[z.good],y[z.good],color=DARK,s=27)
    ax.scatter(z.delta[~z.good],y[~z.good],marker="x",color=GRAY,s=30)
    ax.set(yticks=y,yticklabels=z.star,xlim=(-.080,.055),ylim=(7.6,-.6),
           xlabel="Inferred wavenumber minus W2024 (cm$^{-1}$)")
    ax.tick_params(axis="y",labelsize=9,length=0)
    ax.text(.0,-.29,"Shading ±1 control SD   •   × failed fit criteria   •   dotted line = UCL column 4",
            fontsize=8.5,transform=ax.transAxes)
    for ext in ("pdf","png"):
        fig.savefig("spin."+ext,dpi=180)
    print("Free widths",z[z.good].delta.median(),"control SD",s)


if __name__=="__main__":
    plot()
