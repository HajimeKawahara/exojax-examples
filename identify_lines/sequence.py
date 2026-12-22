"""Count L dwarf checks once per object and show the iron hydride test."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

E = Path("mceg/evidence")
SERIES = ("Blue","CO","Fe","H","K","Rest","Water")
FEH = ("fehT13","fehM13","fehT15","fehT18")


def compare():
    def read(kind):
        return pd.concat([pd.read_csv(E/f"seq{tag}_{kind}.csv") for tag in SERIES])
    data,fit = read("scores"),read("fits")
    assert data.name.nunique()==19
    keys = ["order","name","method"]
    fit["velocity_change"] = fit.rv-fit.start
    d = data[data.scale==1.].merge(fit[keys+["bounds","velocity_change"]],on=keys,validate="m:1")
    np.testing.assert_allclose(d.projected,2*d.score-d.q,atol=1.e-5,rtol=1.e-6)
    group = ["order","target","cut","proposal"]
    keep = ["q","projected","fixed","obs","change","central","bounds","velocity_change"]
    tab = d.set_index(group+["name","method"])[keep].unstack("method")
    rows = []
    for k,x in tab.groupby(level=group):
        # Count only common, finite, nonzero responses in both reductions.
        z = x[(x.q>0).all(axis=1)&x.projected.notna().all(axis=1)]
        if not len(z):
            continue
        strong = (z.q>=1).all(axis=1)
        plus = (z.projected>0).all(axis=1)
        clear = (z.bounds==0).all(axis=1)&(z.velocity_change.abs()<3.).all(axis=1)
        rows.append(dict(zip(group,k))|dict(
            common=len(z),cores=(z.central>0).all(axis=1).sum(),both=plus.sum(),
            neither=(z.projected<0).all(axis=1).sum(),both_fixed=(z.fixed>0).all(axis=1).sum(),
            norm_ge_one=strong.sum(),strong_both=(plus&strong).sum(),
            interior=clear.sum(),interior_both=(clear&plus).sum(),
            q=z.q.mean(axis=1).median(),delta=z.projected.mean(axis=1).median(),
            obs=z.obs.mean(axis=1,skipna=False).dropna().median(),
            change=z.change.mean(axis=1,skipna=False).dropna().median()))
    a = pd.DataFrame(rows)
    assert a.query("order==85 and cut==0.85").interior.max()>10
    a.to_csv("l_sequence.csv",index=False,float_format="%.9g")
    opened = pd.read_csv(E/"open.csv")
    assert set(opened.target)<=set(a.target)


def iron():
    fig,axes = plt.subplots(1,3,figsize=(10,3.25),layout="constrained",width_ratios=(1.3,1,1))
    ref = pd.read_csv(E/"feh_velocity.csv")
    curve = ref[(ref.species=="feh")&~ref.name.isin(["A","B"])].groupby("v")["corr"]
    a = axes[0]
    a.fill_between(curve.mean().index,curve.quantile(.1),curve.quantile(.9),color="#d2e4ec")
    a.plot(curve.mean().index,curve.median(),color="#226090")
    a.set_title("19 L dwarfs   ·   controls",fontsize=11)
    a.set_ylabel("FeH partial correlation")
    a.set_xlabel("Velocity offset (km/s)")
    a.axvline(0,color=".4",ls=":",lw=1.)
    a.axhline(0,color=".8",lw=.7)
    profiles = pd.read_csv(E/"fehM13_profiles.csv")
    for name,ax in zip("AB",axes[1:]):
        g = profiles[profiles.name==name]
        ax.axhline(0,color=".65",lw=.7)
        ax.axvspan(-6,6,color="#efefef")
        for key,title,color in [("r","Observed residual","#333333"),("single10","Nearest FeH ×10","#007768"),
                                ("local10","Nearby FeH ×10","#c35520"),("pair","Water pair","#7171a8")]:
            ax.plot(g.v,g[key],label=title,color=color,lw=1.6)
        ax.set_title(f"Luhman 16{name}   ·   1.62739 µm",fontsize=11)
        ax.set_xlabel("Stellar velocity (km/s)")
        ax.set_ylim(-.055,.055)
    axes[1].set_ylabel("Change in log flux")
    axes[2].tick_params(labelleft=False)
    fig.legend(*axes[1].get_legend_handles_labels(),loc="outside upper center",ncol=4,fontsize=9,frameon=False)
    fig.savefig("feh_profiles.pdf")
    scores = []
    for label in FEH:
        d = pd.read_csv(E/(label+"_scores.csv"))
        L = d[~d.name.isin(["A","B"])]
        assert L.name.nunique()==19
        control = L[(L.target!=1.62739)&(L.proposal=="no_strong")]
        assert len(control)==95
        for key,x in d[d.target==1.62739].groupby("proposal"):
            z = x[~x.name.isin(["A","B"])]
            row = dict(model=label,proposal=key,reference_losses=(control.projected<0).sum(),
                       bounds=(z.at_bound>0).sum(),improve=(z.projected>0).sum(),
                       median=z.projected.median())
            for r in x[x.name.isin(["A","B"])].itertuples():
                for k in ("core","change","projected"):
                    row[k+"_"+r.name] = getattr(r,k)
            scores.append(row)
    pd.DataFrame(scores).to_csv("feh_summary.csv",index=False,float_format="%.10g")


if __name__=="__main__":
    compare()
    iron()
