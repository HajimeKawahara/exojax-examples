"""Summarize the two NH3 orders by date, keeping re-extractions separate."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

E = Path("mceg/evidence")
TAGS = ("Spring","March","Outer","Slit")


def load(prefix):
    return pd.concat([pd.read_csv(E/f"{prefix}{tag}.csv") for tag in TAGS],ignore_index=True)


def summary(d):
    later = d.civil>20190000
    primary = d.tag!="rrSlit"
    subsets = dict(primary=primary,spring=d.tag=="rrSpring",slit=~primary,later=later,
                   later_A=later&(d.component=="A"),later_B=later&(d.component=="B"))
    for group,sel in subsets.items():
        for (model,cut,method,cal,alt),t in d[sel].groupby(
                ["model","cut","method","calibration","alternative"]):
            y = t.groupby(["civil","order"])[["gain","q","h"]].median().unstack()
            assert y.notna().all().all()
            win = y.gain>0
            yield dict(sample=group,model=model,cut=cut,method=method,calibration=cal,alternative=alt,
                       dates=len(y),n81=win[81].sum(),n82=win[82].sum(),both=win.all(axis=1).sum(),
                       summed=(y.gain.sum(axis=1)>0).sum(),gain81=y.gain[81].median(),gain82=y.gain[82].median(),
                       q81=y.q[81].median(),q82=y.q[82].median())


def plot(d):
    p = d.query("tag!='rrSlit' and model=='waterBand81' and cut==.85 and method=='cross'")
    a = p.groupby(["civil","alternative","calibration","order"]).gain.median().unstack([1,2,3])
    keys = [(k,u,m) for k in ("old","drop") for u in ("finite","free") for m in (81,82)]
    grid = a[keys].to_numpy()
    assert np.isfinite(grid).all()
    fig,ax = plt.subplots(figsize=(8.25,7.35))
    fig.subplots_adjust(left=.17,right=.97,bottom=.136,top=.805)
    ax.imshow(grid,cmap="RdBu",vmin=-3.,vmax=3.,aspect="auto")
    for (i,j),v in np.ndenumerate(grid):
        ax.text(j,i,f"{v:+.2f}",ha="center",va="center",fontsize=9,
                color="white" if abs(v)>1.85 else "#142d44")
    ax.set_xticks(range(8),[str(m) for k,u,m in keys])
    ax.xaxis.tick_top()
    dates = pd.to_datetime(a.index.astype(str))
    ax.set_yticks(range(len(a)),dates.strftime("%Y-%m-%d"))
    ax.tick_params(length=0,pad=6,labelsize=9)
    for j,label in enumerate(["Gaussian","Free"]*2):
        ax.text((j+.5)/4,1.052,label,ha="center",transform=ax.transAxes,fontsize=10)
    for j,label in enumerate(["Compared with old positions","Compared with omission"]):
        ax.text((j+.5)/2,1.104,label,ha="center",transform=ax.transAxes,fontsize=11,weight="bold")
    for j in (1.5,3.5,5.5):
        ax.axvline(j,color="white",lw=3 if j==3.5 else 1.5)
    for i in np.where(np.diff(dates.year)!=0)[0]:
        ax.axhline(i+.5,color="white",lw=2.)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(.035,.945,"Does the NH₃ pair improve the fit at 2.18466 µm?",size=16,weight="bold")
    fig.text(.035,.076,"Blue favors the current pair. Red favors the alternative. Colors saturate at ±3.",size=10)
    fig.text(.035,.044,"Nightly median change in fit score for each order, with a different standard star from another night.",size=9)
    fig.text(.035,.019,"Gaussian or free amplitudes for measured calibration differences. Transmission ≥ 0.85. Shared data.",size=9)
    fig.savefig("ammonia_blaze.pdf",metadata={"CreationDate":None})


if __name__=="__main__":
    a = load("blaze").query("blue>=2 and core>=2 and method in ['standard','cross']")
    v = load("verifyCal")
    keys = ["tag","file","order","method","cut"]
    for degree,name in [(1,"fixed"),(2,"quadratic")]:
        b = v[v.calibration==name]
        x = a[a.degree==degree].merge(b,on=keys,validate="1:1")
        assert len(x)==len(b)==(a.degree==degree).sum()
        for k in ("gain","q","h"):
            np.testing.assert_allclose(x[k+"_x"],x[k+"_y"],atol=1.e-9,rtol=1.e-7)
        print(name,len(x))
    d = pd.concat([v,load("beamCal")],ignore_index=True)
    assert not d.duplicated(keys+["calibration","alternative","model"]).any()
    pd.DataFrame(summary(d)).to_csv("ammonia_blaze.csv",index=False,float_format="%.9g")
    plot(d)
