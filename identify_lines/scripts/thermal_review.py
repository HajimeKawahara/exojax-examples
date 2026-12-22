"""Select temperatures off target and compare the sign at held-out velocities."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

E = Path("mceg/evidence")
KEY = ["order","target"]


def choices(d):
    one = d.drop_duplicates(["name","order","temp"])
    grid = one.pivot(index=["name","order"],columns="temp",values="noise").dropna()
    assert grid.columns.tolist()==[1300,1550,1800]
    # Use the same set of orders at all temperatures for each source.
    loss = grid.div(grid.min(axis=1),axis=0)
    common = loss.groupby(level="name").median().idxmin(axis=1)
    return pd.concat([grid.idxmin(axis=1).rename("local"),grid],axis=1).join(
        common.rename("common")).reset_index()


def measurements(d):
    z = d[d.proposal=="peak"].copy()
    peaks = pd.read_csv(E/"shared_peaks.csv").dropna(subset="p_search")
    z = z.merge(peaks[KEY+["v","signed","v0","sign0","v1","sign1","p_search"]],
                how="left",on=KEY,validate="m:1")
    stars = pd.read_csv(E/"analog_register.csv").sort_values(["spin","name"])
    fold = z.name.map(dict(zip(stars.name,np.arange(len(stars))%2)))
    z["group"] = z.name.where(fold.isna(),"L")
    z["expected"] = np.select([fold==0,fold==1],[z.sign1,z.sign0],default=np.sign(z.signed))
    check = np.select([fold==0,fold==1],[z.v1,z.v0],default=z.v)
    np.testing.assert_allclose(z.offset,np.nan_to_num(check))
    z["aligned"] = z.area*z.expected
    z["stable"] = ((z.v0-z.v1).abs()<=6.)&(z.sign0*z.sign1==1)
    z["usable"] = (z.support>=.7)&(z.q>.01)&z.expected.isin([-1,1])
    # Fixed-amplitude tests apply to the full window, including covered wings.
    wide = d.pivot(index=KEY+["name","temp"],columns="proposal",values="gain")
    wide["shift_advantage"] = wide["shift"]-wide[["unchanged","reverse","omit"]].max(axis=1)
    return z.join(wide.drop(columns=["rest","peak"]),on=wide.index.names,validate="1:1")


def compare(z):
    for model in ["common","local",1300,1550,1800]:
        keep = z.temp==(z[model] if isinstance(model,str) else model)
        for (m,t,g),w in z[keep].groupby(KEY+["group"]):
            a = w[w.usable]
            row = w.iloc[0]
            yield dict(order=m,target=t,group=g,model=model,n=len(a),
                       same=int((a.aligned>0).sum()),median=a.area.median(),
                       aligned=a.aligned.median(),v=row.v,stable=row.stable,p_search=row.p_search,
                       tested=len(w),bounds=(w.bounds>0).sum(),noise=w.noise.median())


def plot(z):
    d = pd.read_csv(E/"open.csv").sort_values("region")
    fig,ax = plt.subplots(1,3,figsize=(10,7.3),sharey=True,layout="constrained",
                          gridspec_kw=dict(width_ratios=[1,1,.7]))
    ticks = np.arange(len(d))
    for i,r in enumerate(d.itertuples()):
        a = z[(z.order==r.order)&(z.target==r.target)&z.usable]
        for j,model in enumerate([1300,"common"]):
            w = a[a.temp==(a.common if j else model)]
            s = w[w.group=="L"].area
            if len(s):
                lo,mid,hi = s.quantile([.25,.5,.75])
                ax[j].plot([lo,hi],[i,i],lw=2,color="#336c83")
                ax[j].scatter(mid,i,color="#164862",s=23,zorder=4)
            for c,mark,dy,color in [("A","^",-.16,"#bc4c26"),("B","v",.16,"#8d519c")]:
                y = w.loc[w.group==c,"area"]
                if len(y):
                    ax[j].scatter(y,[i+dy],color=color,marker=mark,s=25,zorder=5)
            if j:
                item = w[w.group=="L"]
                if len(item):
                    ax[2].text(.04,i,f"{(item.aligned>0).sum()}/{len(item)}",va="center")
                    if item.stable.all():
                        ax[2].text(.61,i,f"{item.v.iloc[0]:+g}",va="center")
                else:
                    ax[2].text(.04,i,"—",va="center")
    for j,label in enumerate(["1300 K","Off-target selection"]):
        p = ax[j]
        p.axvline(0,color=".65",lw=.8)
        p.set(title=label,xlabel="Signed area (km/s)",axisbelow=True)
        p.grid(axis="y",alpha=.18)
    ax[0].set_yticks(ticks,[f"{r.target:.5f}   ({r.order})" for r in d.itertuples()])
    ax[0].set(ylabel="Wavelength (µm) and order",ylim=(len(d)-.5,-.5))
    ax[2].set(title="L signs      Δv",xlim=(0,1))
    ax[2].set_axis_off()
    fig.suptitle("Other L dwarfs (median and middle half)     ▲ A     ▼ B\n"
                 "Positive area indicates excess flux. Δv in km/s requires agreement of both halves.",fontsize=11)
    fig.savefig("thermal.pdf")
    plt.close(fig)


if __name__=="__main__":
    data = pd.concat([pd.read_csv(p) for p in sorted(E.glob("temp*.csv"))],ignore_index=True)
    fits = choices(data)
    z = measurements(data).merge(fits[["name","order","local","common"]],
                                 on=["name","order"],how="left",validate="m:1")
    assert z.groupby(KEY+["name","temp"]).size().eq(1).all()
    summary = pd.DataFrame(compare(z))
    for name,table in [("thermal_fits",fits),("thermal_summary",summary),
                       ("thermal_selected",z[z.temp==z.common])]:
        table.to_csv(name+".csv",index=False,float_format="%.9g")
    plot(z)
