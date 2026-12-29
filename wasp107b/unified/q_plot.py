"""Compare two extractions of the same photons at common Q-branch centers."""
import csv
import json
import os
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

from sampling_plot import BLUE, DARK, INK, RED, SOFT, U, read, setup


def spectrum(ax,job):
    r = read(job,"errors")["rows"]
    w,y,lo,hi = [np.array(r[k]) for k in ("w","difference","minimum","maximum")]
    with np.load("work/split/train.npz") as g:
        i = np.searchsorted(g["bwave"],w)
        np.testing.assert_array_equal(g["bwave"][i],w)
        coverage = g["coverage"][i]
    peak = np.argmax(abs(y))
    ok = coverage>=.99
    assert len(w)==23 and ok.sum()==19 and not ok[peak]
    ax.axhline(0,c=INK,lw=.75)
    ax.vlines(w,lo,hi,color="#86a8b7",lw=6,label="Response range")
    ax.plot(w,y,color="#a8bdc6",lw=1,zorder=0)
    ax.plot(w[ok],y[ok],"o",ms=6,color=BLUE,label="Coverage ≥99%")
    ax.plot(w[~ok],y[~ok],"o",ms=7,mew=1.8,mec=RED,mfc="white",label="Partial")
    tag = f"{w[peak]:.5f} µm  ·  {coverage[peak]:.0%} covered"
    ax.text(w[peak]+.002,y[peak],f"{y[peak]:+.0f} ppm",color=RED,weight="bold",va="center")
    ax.text(w[peak]+.002,y[peak]-20,tag,color=INK,fontsize=9,va="center")
    ax.set(xlim=(3.278,3.36),ylim=(-105,210),xticks=np.arange(328,337,2)/100.)
    ax.set_xlabel("Wavelength (µm)",color=INK,labelpad=9)
    ax.set_ylabel("Local depth difference (ppm)",color=INK,labelpad=8)
    ax.grid(axis="y",color=SOFT)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=5,colors=INK)
    ax.legend(ncol=3,loc="lower left",bbox_to_anchor=(-.035,1.02),frameon=False,
              fontsize=9.5,columnspacing=1.,handletextpad=.4)


def comparison(ax,whole,parts,joint):
    rows = {}
    for src in (whole,parts,joint):
        with (U/src/"paths.csv").open() as f:
            for r in csv.DictReader(f):
                if r["law"].startswith("EdgeEE"):
                    name = r["law"][7:] or r["component"]
                    if name=="local":
                        name = "whole"
                    rows.setdefault((src==joint,name),[]).append(r)
    keys = ["covered","others","peak","whole"]
    labels = ["19 complete","Other 22","3.31866 µm","All 23"]
    for i,k in enumerate(keys):
        for changed,c,s in [(False,BLUE,.17),(True,RED,-.17)]:
            total,first,last,_,_ = rows[changed,k]
            assert all(r["stable"]=="True" for r in (total,first,last))
            a,b = [float(r["pooled"]) for r in (first,last)]
            ax.hlines(i+s,0.,max(a,b),lw=6,color=c,alpha=.18)
            ax.hlines(i+s,a,b,lw=1.5,color=c)
            ax.plot(a,i+s,"o",mfc="white",mec=c,mew=1.5,ms=5)
            ax.plot(b,i+s,"o",color=c,ms=5)
            ax.text(max(a,b)+.075,i+s,f"{a:.2f} / {b:.2f}",color=c,va="center",fontsize=9.5)
    ax.axvline(0.,color=INK,lw=.75)
    ax.set(yticks=range(4),yticklabels=labels,xlim=(-.05,2.9),xticks=np.arange(0.,2.6,.5))
    ax.set_xlabel("Change in methane log factor (nat)",color=INK,labelpad=9)
    setup(ax,4)


def main(whole,parts,errors,joint):
    out = Path(os.environ["MCEG_RESULT"])
    fig = plt.figure(figsize=(12.5,5.8))
    text = lambda x,y,s,sz=10,c=INK,w="normal":fig.text(x,y,s,color=c,fontsize=sz,weight=w)
    text(.047,.918,"WASP-107 b   /   Which Q-branch depths change the case for methane?",17,DARK,"bold")
    text(.047,.854,"One G395H transit   ·   Sing et al. minus ExoSpecDB on identical wavelength centers   ·   The other four transits stay fixed",10.5)
    text(.047,.759,"Depths relative to adjacent wavelengths",12,DARK,"bold")
    spectrum(fig.add_axes([.106,.244,.36,.423]),errors)
    text(.545,.759,"Exchanging local depths in two orders",12,DARK,"bold")
    text(.545,.697,"●   Depth only",9.5,BLUE)
    text(.674,.697,"●   Depth and response",9.5,RED)
    comparison(fig.add_axes([.64,.244,.312,.423]),whole,parts,joint)
    text(.047,.081,"Left   ·   The response range spans the computed passband differences for the same planets and stars. The error covariance between reductions is unknown.",9)
    text(.047,.037,"Right   ·   First (○) / last (●) change on 528 centers. Edge with ExoSpecDB covariance. Positive shifts favor methane. Rows overlap.",9)
    fig.savefig(out.with_name("depths.png"),dpi=165)
    plt.close(fig)
    out.write_text(json.dumps(dict(summary="Compare the local Q depths and their influence on methane support at the same 528 centers.")))


if __name__=="__main__":
    main(*sys.argv[1:])
