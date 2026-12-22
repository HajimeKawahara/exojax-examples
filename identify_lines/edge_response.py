"""Separate flux, propagated error and signal-to-noise changes at the order edge."""

from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from edge_contrast import C,E,V,read_order,sample
from edge_register import matched
from epochs import exposures

T = 1.78081
CENTER = np.mean([read_order(c,m)[-1] for c in "AB" for m in (100,101)])
DV = V-CENTER


def measure(pair,native,slit,wave,standard,reg,mode):
    r,ids = pair
    for i in ids:
        data = {}
        for m in (100,101):
            w,f,ef,g,eg = native[m][i].T
            (b,eb,_),(a,ea,_) = slit[m][r.Index]
            x = C*np.log(w/T)
            u = C*np.log(wave[m][r.Index]/T)+r.bvc
            if mode=="index":
                u = x
            elif mode=="align":
                u += reg.at[(m,r.Index),"lag"]
            ok = (ef>0.)&(eg>0.)&(ef<.25)&(eg<.25)
            keep = (ea>0.)&(eb>0.)&(a>4.*ea)&(b>4.*eb)
            std = standard[m][r.Index]
            data[m] = dict(epoch=sample(x,f,ok)-sample(x,g,ok),
                           slit=sample(u,a,keep)-sample(u,b,keep),
                           epoch_err=sample(x,ef,ok)-sample(x,eg,ok),
                           slit_err=sample(u,ea,keep)-sample(u,eb,keep),
                           standard=sample(u,std,std>0.))
        d = {k:data[101][k]-data[100][k] for k in data[100]}
        d["gain"] = d["epoch"]-d["slit"]
        d["noise"] = d["epoch_err"]-d["slit_err"]
        d["snr"] = d["gain"]-d["noise"]
        ok = np.isfinite(sum(d.values()))
        blue = ok&(DV>=-75.)&(DV<=-32.)
        if blue.sum()<7:
            continue
        # Subtract a mean on exactly the same samples so log ratios add.
        yield pd.DataFrame(dict(day=r.civil,visit=r.Index,epoch_id=i,mode=mode,v=DV[ok],
                           **{k:y[ok]-y[blue].mean() for k,y in d.items()}))


def plot(data,core):
    q = data.query("mode=='align' and v<=18").groupby(["day","v"]).median(numeric_only=True)
    n = q.groupby("v").size()
    q = q.loc[q.index.get_level_values("v").isin(n[n>=10].index)].groupby("v")
    red,blue,black = "#a34820","#12688d","#253845"
    fig,axs = plt.subplots(3,1,figsize=(8,7.7),gridspec_kw={"height_ratios":[1.2,1.,.9]})
    fig.subplots_adjust(left=.135,right=.94,bottom=.146,top=.873,hspace=.54)
    fig.text(.09,.942,"An order-edge check at 1.78081 µm",size=16,color=black,weight="bold")
    fig.text(.09,.906,"IGRINS    /    Luhman 16 A and B    /    42 exposures in 21 RRISA groups on 12 dates",size=10)
    for ax in axs:
        ax.spines[["top","right"]].set_visible(False)
        ax.axhline(0,color="#9aa7aa",lw=.8)
        ax.tick_params(labelsize=9)
    for ax,keys in zip(axs,[["epoch","slit"],["gain","noise","snr"]]):
        ax.axvspan(-75,-32,fc=blue,alpha=.06)
        ax.axvspan(-6,6,fc=red,alpha=.08)
        for k in keys:
            label,col = dict(epoch=("Published epochs",red),slit=("PSF extraction",blue),
                             gain=("Flux difference",black),noise=("Error difference",red),
                             snr=("S/N difference",blue))[k]
            s = q[k].median()
            ax.plot(s.index,s,lw=1.7,color=col,label=label)
            if ax is axs[0]:
                ax.fill_between(s.index,q[k].quantile(.25),q[k].quantile(.75),color=col,alpha=.16,lw=0)
        ax.set_xlim(-96,17)
        ax.legend(loc="upper left",frameon=False,fontsize=8.5,ncol=3)
    axs[0].set_ylabel("Order contrast")
    axs[1].set_ylabel("Epoch − PSF")
    axs[1].set_xlabel("Velocity relative to the mean A/B reference (km/s)")
    x = core.query("mode=='align'").groupby("day").median(numeric_only=True)
    for j,(_,d) in enumerate(x.iterrows()):
        axs[2].plot([j,j],[d.slit,d.epoch],color="#9fb6bc",lw=1.)
        axs[2].scatter([j,j],[d.slit,d.epoch],c=[blue,red],s=25,zorder=3)
    axs[2].set_ylabel("Core contrast")
    axs[2].set_xticks(range(len(x)),[str(day)[4:6]+"/"+str(day)[6:] for day in x.index])
    axs[2].set_xlabel("2018 observing date")
    fig.text(.09,.033,"Contrast is the change in ln(A/B) in order 101 minus order 100 relative to the blue band. The core spans ±6 km/s.\nCurves show medians over dates with at least 10 dates per bin. Bands mark the middle half of date values.\nThe middle panel uses propagated errors for a diagnostic decomposition. Both reductions share exposures.",fontsize=8.7,color=black)
    fig.savefig("edge_response.pdf",metadata={"CreationDate":None})


if __name__=="__main__":
    log = pd.read_csv(E+"rrSpring_archive.csv")
    reg = pd.read_csv(E+"edge_register.csv").groupby(["order","visit"]).median(numeric_only=True)
    data = np.load("data/rrSpring.npz")
    spectra = dict(zip(data["orders"],data["spectra"].swapaxes(0,1)))
    wave = {m:q[:,0] for m,q in spectra.items()}
    standard = {m:q[:,5] for m,q in spectra.items()}
    slit = np.load("data/rrSlit.npz")
    traces = {m:slit[str(m)] for m in [100,101]}
    with ZipFile("data/each_epoch_spectra.zip") as z:
        native = {m:exposures(z,m)[0] for m in traces}
    frame = pd.concat(d for pair in matched(log) for mode in ["index","align","wave"]
                      for d in measure(pair,native,traces,wave,standard,reg,mode))
    keys = ["day","visit","epoch_id","mode"]
    cells = frame.loc[abs(frame.v)<=6.].groupby(keys)
    core = cells.mean().join(cells.size().rename("points")).reset_index().query("points>=2")
    np.testing.assert_allclose(core.gain,core.snr+core.noise,atol=1.e-12)
    core.to_csv("edge_response.csv",index=False,float_format="%.9g")
    frame.query("mode=='align'").groupby(["day","v"]).median(numeric_only=True).to_csv(
        "edge_response_day.csv",float_format="%.9g")
    plot(frame,core)
