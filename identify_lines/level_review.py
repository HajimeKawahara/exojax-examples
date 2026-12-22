"""Check transfer of a common upper-state energy to different L-dwarf lines."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

E = Path("mceg/evidence")
PRIMARY = {153353:181111,282830:263933,289313:258019,351571:320256}
ID = ["u","l","order","name"]


def profiles(d):
    a = d[d.proposal=="proposal"].set_index(ID)
    z = d[~d.proposal.str.startswith("grid")].pivot(index=ID,columns="proposal",values="gain")
    scan = d[d.proposal.str.startswith("grid")].pivot(index=ID,columns="shift",values="gain")
    assert len(a)==len(z)==len(scan) and z.shape[1]==6 and scan.shape[1]==21
    np.testing.assert_allclose(scan.iloc[:,10],z.unchanged,atol=1.e-6,rtol=1.e-6)
    scan.columns = scan.columns.round(2)
    scan = scan.sub(z.unchanged,axis=0)
    out = a[["target","temp","du","before","after","q","noise","bounds"]].join(z)
    ctrl = ["unchanged","reverse","omit","half","strong"]
    out["vs_original"] = z.proposal-z.unchanged
    out["vs_controls"] = z.proposal-z[ctrl].max(axis=1)
    out["best"] = scan.idxmax(axis=1)
    out["coverage"] = out[["before","after"]].min(axis=1)
    return out,scan


def summary(a,scan):
    for cut in [.3,.7,.9]:
        w = a[a.coverage>=cut]
        for (u,l,m),g in w.groupby(level=["u","l","order"]):
            pred = g.du.iloc[0]
            local = scan.loc[g.index].median()
            r = dict(u=u,l=l,order=m,target=g.target.iloc[0],primary=PRIMARY[u]==l,cut=cut,
                     du=pred,n=len(g),positive=(g.vs_original>0).sum(),
                     beats_controls=(g.vs_controls>0).sum(),median_q=g.q.median(),
                     median_gain=g.vs_original.median(),advantage=g.vs_controls.median(),
                     bounds=(g.bounds>0).sum(),optimum=local.idxmax(),peak=g.best.median())
            # Omit both orders of the same transition. Give each remaining
            # transition equal weight and collapse duplicate measurements by star.
            others = w.loc[(w.index.get_level_values("u")==u)&(w.index.get_level_values("l")!=l)]
            h = scan.loc[others.index].groupby(level=["l","name"]).mean()
            support = h.groupby(level="l").size()
            lines = h.groupby(level="l").median().loc[support>=5]
            r["training_lines"] = len(lines)
            if len(lines):
                shift = lines.mean().idxmax()
                v = scan.loc[g.index,shift]
                r.update(transfer=shift,transfer_better=(v>0).sum(),transfer_median=v.median())
            yield r


def plot(a,scan):
    fig,axes = plt.subplots(2,2,figsize=(10.,7.8),layout="constrained")
    for ax,(u,l) in zip(axes.flat,PRIMARY.items()):
        w = a.loc[(a.index.get_level_values("u")==u)&(a.coverage>=.7)]
        ax.axhline(0,color=".6",lw=.75)
        ax.axvline(0,color=".6",lw=.75)
        ax.axvline(w.du.iloc[0],color="#ae4121",ls="--",lw=1.4)
        for (lower,m),s in w.groupby(level=["l","order"]):
            y = scan.loc[s.index].median()
            lab = f"{s.target.iloc[0]:.6f} µm, m={m}, n={len(s)}"
            primary = lower==l
            ax.plot(y.index,y,ls="-" if primary else ":",lw=2.2 if primary else 1.8,label=lab)
        ax.set_title(f"Upper state {u}",fontsize=11)
        ax.legend(fontsize=8,frameon=False,loc="upper center",bbox_to_anchor=(.5,-.09),
                  ncol=2,columnspacing=1.1,handlelength=1.6)
        ax.set(xlim=(-.4,.4))
    fig.supxlabel("Change to the upper energy (cm⁻¹)     ·     dashed line shows the proposed correction",fontsize=10)
    fig.supylabel("Median projected improvement over zero shift",fontsize=10)
    fig.savefig("level_curves.pdf")
    plt.close(fig)


if __name__=="__main__":
    d = pd.concat(pd.read_csv(p) for p in sorted(E.glob("levels[0-9]*.csv")))
    a,scan = profiles(d)
    a.to_csv("level_stars.csv",float_format="%.10g")
    pd.DataFrame(summary(a,scan)).to_csv("level_summary.csv",index=False,float_format="%.10g")
    plot(a,scan)
