"""Separate repeatability in Luhman 16 from evidence on the energy shift."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

E = Path("mceg/evidence")
ORDERS = [72,86,103,117]
MAIN = 320256


def nights(m):
    d = pd.concat([pd.read_csv(E/f"up{k}{m}_scores.csv") for k in ["RR","Dual"]])
    d = d[(d.cut==.85)&(d.scale==1.)]
    for (site,tag),z in d.groupby(["target","tag"]):
        index = ["civil","component","file"]
        p = z.pivot(index=index,columns="proposal",values="projected")
        f = z.pivot(index=index,columns="proposal",values="fixed")
        q = z[z.proposal=="proposal"].set_index(index)
        best = p[["omit","unchanged","strong","half","reverse"]].max(axis=1)
        frame = pd.DataFrame(dict(change=p.proposal-p.unchanged,vs_best=p.proposal-best,
                             fixed=f.proposal-f.unchanged,q=q.q,core=q.central,
                             atlas=p.atlas-p.unchanged,column=p.column-p.unchanged))
        for component,a in [("all",frame),*frame.groupby(level=1)]:
            daily = a.groupby(level=0).median()
            yield dict(target=site,order=m,series=tag,component=component,
                       files=len(a),dates=len(daily),improved=(a.change>0).sum(),
                       also_fixed=(a.fixed>0).sum(),beats_controls=(a.vs_best>0).sum(),
                       dates_better=(daily.change>0).sum(),dates_best=(daily.vs_best>0).sum(),
                       **daily.median().to_dict())


def stars():
    for tag,temp in [("cool",2300),("star",2600),("hot",3200)]:
        d = pd.read_csv(E/f"{tag}351_scores.csv")
        for l,x in d[~d.star.str.startswith("J_spot")].groupby("l"):
            scores = x.groupby(["star","variant"]).gain.median().unstack()
            y = x[x.variant.str.startswith("step")]
            curve = y.groupby(["star","delta"]).gain.median().unstack()
            b = curve.sub(scores.unchanged,axis=0)
            np.testing.assert_allclose(b[0.],0.,atol=1.e-7)
            np.testing.assert_allclose(b[-.24],scores.proposal-scores.unchanged,atol=1.e-7)
            best = scores[["unchanged","reverse","unchanged_half","unchanged_strong","unchanged_omit"]].max(axis=1)
            yield l,temp,b,dict(l=l,temp=temp,stars=len(b),target=x.target.iloc[0],
                  improved=(b[-.24]>0).sum(),vs_reverse=(b[-.24]>b[.24]).sum(),
                  beats_controls=(scores.proposal>best).sum(),optimum=b.median().idxmax(),
                  median_peak=b.idxmax(axis=1).median(),median_gain=b[-.24].median())


def profiles(ax,m,site):
    d = pd.read_csv(E/f"upDual{m}_profiles.csv")
    d = d[(d.tag=="rrSlit")&np.isclose(d.target,site,rtol=0.,atol=1.e-7)]
    x = np.arange(-50.,51.)
    for c,col in zip("AB",["#096e67","#a14524"]):
        rows = []
        for _,s in d[d.component==c].groupby(["civil","file"]):
            y = s[["residual","proposal"]].to_numpy()-s.unchanged.to_numpy()[:,None]
            y[s.tr<.85] = np.nan
            rows.append([np.interp(x,s.v,g,left=np.nan,right=np.nan) for g in y.T])
        a = np.array(rows)
        keep = np.isfinite(a[:,0]).sum(0)>=len(a)/2
        z = np.full((2,len(x)),np.nan)
        z[:,keep] = np.nanmedian(a[:,:,keep],axis=0)
        ax.plot(x,z[0],color=col,alpha=.8,lw=1.3,label=c+" residual")
        ax.plot(x,z[1],color=col,ls="--",lw=1.8,label=c+" prediction")
    ax.axhline(0,color=".6",lw=.7)
    ax.set(xlim=(-50,50),xlabel="Velocity (km/s)",ylabel="Flux change",title=f"2018 PSF extraction at {site:.6f} µm")


def run():
    rr = pd.DataFrame([row for m in ORDERS for row in nights(m)])
    rr.to_csv("companion_nights.csv",index=False,float_format="%.9g")
    obs = list(stars())
    pd.DataFrame([r for _,_,_,r in obs]).to_csv("companion_stars.csv",index=False,float_format="%.10g")
    fig,axes = plt.subplots(2,2,figsize=(9,6.3),layout="constrained")
    profiles(axes[0,0],103,1.73535)
    profiles(axes[0,1],86,2.083131637)
    axes[0,0].legend(fontsize=7,ncol=2,frameon=False)
    for ax,l in zip(axes[1],[MAIN,370395]):
        ax.axvspan(-.32,-.16,color="#ffe2ba",label="Companion estimates")
        ax.axvline(0,color=".65",lw=.8)
        ax.axhline(0,color=".65",lw=.8)
        for (_,temp,b,r),color in zip([z for z in obs if z[0]==l],["#4279ad","#096e67","#a14524"]):
            ax.plot(b.columns,b.median(),color=color,label=f"{temp} K")
        ax.set(title=f"{len(b)} comparison stars at {r['target']:.6f} µm",
               xlabel="Upper energy shift (cm⁻¹)",ylabel="Median projected gain")
    axes[1,1].legend(fontsize=7,frameon=False,loc="best")
    fig.suptitle("Water level 351571   /   Test of a −0.24 cm⁻¹ shift")
    fig.savefig("companion.pdf",metadata={"CreationDate":None})
    print(len(rr),len(obs))


if __name__=="__main__":
    run()
