"""Show the distinction between a complete methane band and the detail inside it."""
import csv
import os
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np

from sampling_plot import BLUE, DARK, INK, RED, SOFT, U, read


def depths(ax):
    with np.load("work/split/train.npz") as g:
        w,x = g["wave"],g["bwave"]
        y = np.load("work/gpu/score/released.npy")
        z = g["u"]
        np.testing.assert_allclose(g["b"]@y,z,rtol=0.,atol=1.e-7)
        keep = (w>=3.05)&(w<=3.55)&g["use"]
        with np.load("work/gpu/singData/public.npz") as r:
            sing = 1.e6*r["radius"][g["bin_index"]]**2
            np.testing.assert_array_equal(x,r["wave"][g["bin_index"]])
    assert np.array_equal(np.flatnonzero(keep&((y>21500)|(y<19800))),[328])
    ax.axvspan(3.05,3.28,color="#e7f3f3",lw=0)
    ax.axvspan(3.28,3.36,color="#ffefe2",lw=0)
    ax.scatter(w[keep],y[keep],s=10,color="#798d9a",alpha=.40,lw=0,label="Native columns")
    ax.plot(x,z,"o",ms=3.8,color=BLUE,label="ExoSpecDB means")
    ax.plot(x,sing,"+",ms=6,color=RED,label="Sing et al.")
    ax.plot(w[328],21380,marker="^",color=INK,ms=6)
    with (U/"uShortAtlas/channels.csv").open() as f:
        row, = [r for r in csv.DictReader(f) if r["instrument"]=="G395H" and float(r["micron"])==w[328]]
    assert float(row["data_ppm"])==y[328]
    note = f"{y[328]:,.0f} ± {float(row['sd_ppm']):,.0f} ppm"
    ax.text(w[328]+.005,21375,note,va="center",fontsize=9,color=INK)
    ax.text(3.256,21375,"Blue side",ha="right",va="center",color=BLUE,weight="bold")
    ax.text(3.32,21375,"Q branch",ha="center",va="center",color=RED,weight="bold")
    ax.set(xlim=(3.05,3.55),ylim=(19800,21500),yticks=[20000,20500,21000],
           xticks=[3.05,3.10,3.15,3.20,3.25,3.28,3.32,3.36,3.40,3.45,3.50,3.55])
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=INK,length=0,pad=5)
    ax.set_ylabel("Transit depth (ppm)",color=INK)
    ax.set_xlabel("Wavelength (µm)",color=INK)
    ax.grid(True,axis="y",color="#d9e2e4",lw=.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False,ncol=3,loc="lower right",bbox_to_anchor=(1.,.995),
              columnspacing=1.2,handletextpad=.35,fontsize=9.5)


def point(ax,i,v,color):
    mid,lo,hi = v
    ax.hlines(i,0.,mid,color=color,alpha=.23,lw=6)
    ax.hlines(i,lo,hi,color=color,lw=1.7)
    ax.vlines([lo,hi],i-.058,i+.058,color=color,lw=1.3)
    ax.plot(mid,i,"o",ms=6,color=color)
    if mid>0:
        ax.text(hi+.13,i,f"+{mid:.2f}",color=color,va="center",weight="bold")
    else:
        ax.text(lo-.13,i,f"{mid:.2f}".replace("-","−"),color=color,va="center",ha="right",weight="bold")


def main(bands,branch):
    out = Path(os.environ["MCEG_RESULT"])
    fig = plt.figure(figsize=(12.8,7.8))
    text = lambda x,y,s,size=10,c=INK,w="normal":fig.text(x,y,s,color=c,fontsize=size,weight=w)
    text(.054,.926,"WASP-107 b   /   Why the center gives less support for methane",18,DARK,"bold")
    text(.054,.875,"One G395H transit   ·   Two reductions   ·   The other four transits remain in every fit",11)
    depths(fig.add_axes([.124,.555,.835,.255]))
    text(.054,.410,"Restoring each wavelength range",12,DARK,"bold")
    text(.054,.369,"●  Blue side",10,BLUE)
    text(.153,.369,"●  Q branch",10,RED)
    text(.54,.410,"Restoring the Q branch in stages",12,DARK,"bold")
    text(.54,.369,"The first two predictions use the same 23 means.")
    ax = fig.add_axes([.164,.145,.324,.194])
    with (U/bands/"bands.csv").open() as f:
        rows = {r["relative_to"]:r for r in csv.DictReader(f)}
    for i,k in enumerate(("native","means","sing")):
        for name,c,offset in (("core",RED,.17),("blue",BLUE,-.17)):
            r = rows["Edge-"+k+"-"+name]
            assert r["stable"]=="True"
            point(ax,i+offset,[float(r[s]) for s in ("pooled","low","high")],c)
    ax.set_yticks([0,1,2],["3,007 columns","528 means","Sing, 576"])
    ax.set_xlim(-3.2,5.85)
    setup(ax)
    ax = fig.add_axes([.718,.145,.237,.194])
    t = read(branch,"interaction")["closure"]
    for i,j in enumerate([5,1,0]):
        assert t["stable"][j]
        point(ax,i,[t[s][j] for s in ("pooled","low","high")],DARK if i==0 else RED)
    ax.set_yticks([0,1,2],["Resolve center too","Given outside columns","Given outside means"])
    ax.set_xlim(-.15,3.15)
    setup(ax)
    text(.054,.049,"Edge likelihood   ·   Positive values favor methane. Whiskers show the spread across accepted seed pairs. The tests use overlapping data.",9.5)
    fig.savefig(out.with_name("branch.png"),dpi=165)
    plt.close(fig)


def setup(ax):
    ax.set_ylim(-.52,2.52)
    ax.axvline(0.,color=INK,lw=.8)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=5,colors=INK)
    ax.grid(True,axis="x",color=SOFT,lw=.8)
    ax.set_xlabel("Change in methane log factor (nat)",color=INK)


if __name__=="__main__":
    main(*sys.argv[1:])
