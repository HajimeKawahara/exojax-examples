"""Plot one transit at two samplings and the public extraction."""
import json
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from forecast import read, ROOT
from observations import inputs, Observation, total

INK,BLUE,RED,GREEN,GRAY = "#162F45","#156292","#C34D24","#087962","#778998"


def style():
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"legend.fontsize":9,
        "axes.spines.right":False,"axes.spines.top":False,"axes.labelcolor":INK,"axes.titlecolor":INK,
        "axes.titleweight":"bold","axes.titlelocation":"left","text.color":INK,"axes.edgecolor":"#A7B5C0",
        "xtick.color":INK,"ytick.color":INK,"axes.axisbelow":True,"legend.frameon":False,
        "grid.color":"#DCE3E8","grid.linewidth":.65,"axes.grid":True,"axes.grid.axis":"y",
        "axes.formatter.useoffset":False,"figure.dpi":110,"savefig.dpi":145,"savefig.facecolor":"white"})


def offset(obs,y):
    return 150.**2*obs.d@obs.solve(obs.data-obs.observe(y))


def main():
    style()
    out = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    d = read("singData/public.npz")
    data = np.load(ROOT/"score/released.npy")
    obs = Observation(data,total(g,"correlated"),g["wave"])
    fitted = read("isoAll/fits.npz")
    step = offset(obs,fitted["uniform_y"])
    pred = fitted["uniform_y"]+step*obs.d
    sing = d["radius"]**2*1.e6
    strict = g["coverage"]>=.99
    fig = plt.figure(figsize=(12.1,8.6),layout="constrained")
    grid = fig.add_gridspec(3,2,height_ratios=[1.4,.58,1.04])
    top = fig.add_subplot(grid[0,:])
    middle = fig.add_subplot(grid[1,:],sharex=top)
    fig.suptitle("WASP-107 b     /     One G395H transit, two reductions",x=.058,ha="left",
                 fontsize=16,fontweight="bold")
    w,x = obs.wave,g["bwave"]
    top.scatter(w,data,s=5,alpha=.3,color=GRAY,edgecolors="none",label="ExoSpecDB columns")
    top.scatter(d["wave"],sing,s=7,alpha=.72,color=RED,edgecolors="none",label="Sing et al. Fig. 2")
    top.scatter(x,g["u"],s=7,alpha=.8,color=BLUE,edgecolors="none",label="ExoSpecDB means")
    for i in (0,1):
        k = g["d"]==i
        top.plot(w[k],pred[k],color=INK,lw=.86,label=None if i else "Native ExoJAX fit")
    top.set(xlim=(2.79,5.24),ylim=(18450,23500),ylabel="Transit depth (ppm)")
    for i in np.flatnonzero((data>23500)|(data<18450)):
        sign = 1 if data[i]>23500 else -1
        bound = 22700 if sign>0 else 18550
        top.scatter(w[i],bound,marker="^" if sign>0 else "v",color=GRAY,s=20)
        top.annotate(f"{data[i]:,.0f}",(w[i],bound),xytext=(7,0),textcoords="offset points",
                     color=INK,fontsize=8,va="center")
    top.legend(loc="upper left",ncols=4,markerscale=2)
    top.tick_params(labelbottom=False)
    for ax in (top,middle):
        ax.axvspan(w[g["d"]==0].max(),w[g["d"]==1].min(),color="#F1F3F6",zorder=-1)
    mid = g["u"][strict]-sing[d["strict"]]
    np.testing.assert_allclose(mid,d["delta"])
    middle.axhline(0,color=INK,lw=.8)
    middle.scatter(x[strict],mid,s=9,color=GREEN,edgecolors="none")
    middle.set(ylabel="Difference (ppm)",xlabel="Wavelength (µm)")
    middle.set_title("ExoSpecDB minus Sing et al.    /    357 intervals with ≥99% coverage",fontsize=10)
    for j,(a,b,key,title) in enumerate([(3.145,3.39,"noCH4","Methane near 3.3 µm"),
                                         (4.535,4.86,"noCO","CO near 4.7 µm")]):
        ax = fig.add_subplot(grid[2,j])
        sel = (w>=a)&(w<=b)
        m = (x>=a)&(x<=b)
        ax.scatter(w[sel],data[sel],s=11,color=GRAY,alpha=.55,edgecolors="none")
        ax.scatter(x[m],g["u"][m],s=14,color=BLUE,alpha=.9,edgecolors="none")
        ax.plot(w[sel],pred[sel],color=INK,lw=1.25,label="Seven gases")
        target = "CH₄" if key=="noCH4" else "CO"
        other = fitted[key+"_y"]
        ax.plot(w[sel],(other+offset(obs,other)*obs.d)[sel],color=RED,lw=1.25,ls="--",
                label="Refit without "+target)
        ax.set(xlim=(a,b),xlabel="Wavelength (µm)")
        ax.set_title(title,fontsize=11)
        ax.margins(y=.22)
        if j:
            ax.set_ylim(18450,23200)
            low = np.flatnonzero(sel&(data<18450))
            ax.scatter(w[low],np.full(len(low),18550),marker="v",color=GRAY,s=18)
        if not j:
            ax.set_ylabel("Transit depth (ppm)")
        ax.legend(loc="upper right",ncols=2)
    fig.savefig(out.with_name("spectrum.png"))
    out.write_text(json.dumps(dict(summary="Depths plotted without vertical rescaling. Separate refits include their fitted detector offsets.",
        metrics={"detector_offset":dict(value=step,unit="ppm")})))


if __name__=="__main__":
    main()
