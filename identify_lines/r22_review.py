"""Summarize the water frequency test without counting repeat spectra as stars."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

E = Path("mceg/evidence")
DARK,TEAL,RED,GRAY = "#182F43","#007C72","#B44A2C","#6B7987"


def read(tag,kind):
    return pd.read_csv(E/f"{tag}_{kind}.csv")


def stars():
    ids = ["u","filename","chip"]
    curves = {}
    rows = []
    for tag in ["rzStd","rzRaw","rzCool","rzHot"]:
        fits,scores,v = (read(tag,k) for k in ("fits","scores","samples"))
        a = fits.query("success and abs(rv_shift)<2.95 and blur<7.95")
        for center in (0.,-9.44):
            counts = v[v.core&(abs(v.v-center)<3.)].groupby(ids).size()
            a = a.merge(counts[counts>=2].rename(str(center)),on=ids,validate="1:1")
        for subset,d in [("all",scores),("coverage",scores.merge(a[ids],on=ids,validate="m:1"))]:
            for u,f in d.groupby("u"):
                by_star = f.groupby(["source","variant"]).gain.median().unstack()
                change = by_star.proposal-by_star.original
                curve = by_star.drop(columns=["proposal","network","original"]).sum()
                curve.index = curve.index.astype(float)
                curve = curve.sort_index()
                curves[tag,subset,u] = curve
                norm = f[f.variant=="proposal"].groupby("source").norm.median()
                rows.append(dict(setting=tag,subset=subset,u=u,traces=f[ids].drop_duplicates().shape[0],
                    stars=len(change),over_original=sum(change>0.),over_omit=sum(by_star.proposal>0.),
                    over_w24=sum(by_star.proposal>by_star.network),median=change.median(),
                    peak=curve.idxmax(),norm=norm.median()))
    return pd.DataFrame(rows),curves


def transfer():
    for tag in ("rrRZ","stdRZ","dualRZ","esoRZ"):
        d = read(tag,"scores").query("target==2.32248 and core>=2")
        keys = ["civil"]
        if tag=="esoRZ":
            d = d.query("method=='dual' and power==60000")
            keys = ["frame","component"]
        if tag=="dualRZ":
            d = d.query("tag=='rrSlit'")
            keys = ["file"]
        for case,g in d.groupby("case"):
            grouped = g.groupby(keys+["proposal"]).median(numeric_only=True)
            y = grouped.gain.unstack()
            q = grouped.retained.unstack().linked
            yield dict(sample=tag,case=case,n=len(y),linked=sum(y.linked>0.),
                       move_after_ch4=sum(y.low_and_linked>y.low_ch4),
                       low_ch4=sum(y.low_ch4>0.),joint=sum(y.low_and_linked>0.),
                       over_omit=sum(y.linked>y.remove) if "remove" in y else np.nan,
                       median=y.linked.median(),retained=q.median())


def figure(stats,curves):
    lines = read("r22","lines")
    spot = pd.concat([read(k,"profiles") for k in ("osShort","osK")]).query("spectrum==92")
    plt.rcParams.update({"font.size":9,"axes.spines.right":False,"axes.spines.top":False,
        "axes.edgecolor":"#ADBAC2","xtick.color":DARK,"ytick.color":DARK,"text.color":DARK,
        "axes.labelcolor":DARK,"axes.titlecolor":DARK,"pdf.fonttype":42})
    fig = plt.figure(figsize=(11,10.3))
    def caption(y,s):
        fig.text(.075,y,s,fontsize=12,weight="bold")
    def row(y,h,n):
        return fig.subplots(1,n,gridspec_kw=dict(left=.078,right=.977,top=y,bottom=y-h,wspace=.31))
    fig.text(.075,.96,"A high-J water line near the CO 3–1 head",fontsize=19,weight="bold")
    fig.text(.075,.934,"2.32248 µm    /    POKAZATEL 426250 ← 395348    /    "
                      "Trial displacement +0.14877 cm$^{-1}$ relative to W2024",fontsize=10)
    caption(.881,"1    The same displacement in the 1992 NSO sunspot atlas")
    axes = row(.825,.144,3)
    for ax,(u,l) in zip(axes,[(426250,444215),(426250,395348),(444245,426221)]):
        v = spot[(spot.u==u)&(spot.l==l)]
        r = lines[(lines.u==u)&(lines.l==l)].iloc[0]
        x = v.x-r.proposed
        for k,color,ls,label in [("old",RED,"--","Original upper energy"),
                 ("proposed",TEAL,"-","Transferred displacement")]:
            ax.plot(x,v[k]-v.omit,ls,color=color,lw=1.9,label=label)
        ax.scatter(x,v.y-v.omit,s=6,color=DARK,label="Observed",zorder=1)
        ax.axhline(0.,color=GRAY,lw=.6,zorder=0)
        ax.set(xlim=(-.325,.205),xlabel="Offset from prediction (cm$^{-1}$)")
        ax.set_title(f"{r.proposed:.5f} cm$^{{-1}}$",weight="bold",pad=6)
    axes[0].set_ylabel("Flux minus omission model")
    axes[1].legend(loc="lower center",bbox_to_anchor=(.5,1.19),ncol=3,frameon=False)
    caption(.605,"2    Line positions from narrow stellar spectra")
    axes = row(.545,.141,3)
    for ax,u in zip(axes,[426250,444245,474081]):
        p = stats.query("setting=='rzStd' and subset=='all' and u==@u").iloc[0]
        y = curves["rzStd","all",u]
        ax.axhline(0,color=GRAY,lw=.6)
        ax.axvline(0.,color=RED,lw=1,ls="--",label="W2024")
        ax.axvline(.1487697,color=TEAL,lw=1.4,ls=":",label="Torch prediction")
        ax.plot(y.index,y/p.stars,color=DARK,lw=1.7,label="Mean over stars")
        ax.set(xlabel="Offset from W2024 (cm$^{-1}$)",xlim=(-.16,.32))
        ax.set_title(f"{u}    /    peak {p.peak:+.2f}    /    {p.stars} stars",weight="bold",pad=7)
    axes[0].set_ylabel("Projected gain over omission")
    axes[1].legend(loc="lower center",bbox_to_anchor=(.5,1.19),ncol=3,frameon=False)
    caption(.323,"3    The line shift explains only part of the Luhman 16 residual")
    axes = row(.263,.147,2)
    for ax,tag,title in zip(axes,["rrR22","esoR22"],["IGRINS   /   2020–21","CRIRES+   /   2023"]):
        d = read(tag,"profiles").query("target==2.32248 and tr>=.85").copy()
        if tag=="rrR22":
            d = d.query("civil>=20200000").copy()
        else:
            d = d.query("method=='dual' and power==60000").copy()
            d["civil"] = d.frame
        d["bin"] = 4.*np.round(d.v/4.)
        group = d.groupby(["civil","component","bin"])[["residual","torch"]].median()
        mean = group.groupby("bin").median()*100.
        ax.axhline(0.,color=GRAY,lw=.6)
        ax.axvline(0.,color=GRAY,lw=.6,ls="--")
        for k,c,label in [("residual",DARK,"Observed minus baseline"),("torch",TEAL,"Water move")]:
            ax.plot(mean.index,mean[k],"o-",color=c,ms=3,lw=1.5,label=label)
        ax.set(xlim=(-45,45),xlabel="Velocity from 2.32248 µm (km s$^{-1}$)")
        ax.set_title(title,weight="bold")
    axes[0].set_ylabel("Flux difference (%)")
    axes[0].legend(loc="lower left",bbox_to_anchor=(.50,1.19),ncol=2,frameon=False)
    fig.text(.075,.046,"Bottom panels show medians across components and dates or frames at transmission ≥ 0.85. "
                       "The curves use fixed line strength.",color=GRAY)
    fig.text(.075,.028,"The trial moves five connected levels. Several accepted laboratory transitions to other levels disagree. "
                       "The identification remains tentative.",color=GRAY)
    fig.savefig("r22_review.pdf",metadata={"CreationDate":None})
    plt.close(fig)


if __name__=="__main__":
    stats,curves = stars()
    stats.to_csv("r22_stars.csv",index=False,float_format="%.9g")
    pd.DataFrame(transfer()).to_csv("r22_transfer.csv",index=False,float_format="%.9g")
    figure(stats,curves)
