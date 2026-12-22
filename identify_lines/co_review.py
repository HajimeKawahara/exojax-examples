"""Evaluate the paired CO lobes once per date and show the resolved spectra."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from check_atlas import C

E = Path("mceg/evidence")
BLUE,RED = 2.29338,2.29393


def checks():
    for tag in ["rrFree76","rrFree77","rrFree78","dualFree78","esoFree"]:
        d = pd.read_csv(E/(tag+"_scores.csv"))
        ref = pd.read_csv(E/(tag.replace("Free","Extent")+"_scores.csv"))
        keys = ["component","target","proposal"]
        if tag=="esoFree":
            keys += ["chip","frame","power","method"]
        else:
            keys += ["file","tag"]
        base = d.query("scenario=='reference' and window=='single'")
        z = base.merge(ref.query("cut==.85 and scale==1"),on=keys,validate="1:1")
        assert len(z)==len(base) and d.retained.max()<=1.00000001
        np.testing.assert_allclose(z.projected_x,z.projected_y,atol=1.e-7)
        if tag=="esoFree":
            date, = pd.read_csv(E/"eso_split.csv").raw.str[6:16].unique()
            d = d.query("method=='dual' and power==60000").assign(civil=int(date.replace("-","")))
        if tag=="dualFree78":
            d = d[d.tag=="rrSlit"]
        d = d[d.proposal=="lab"]
        labels = ["target","window","scenario","civil"]
        day = d.groupby(labels)[["projected","retained","q"]].median()
        yield day.reset_index().assign(source=tag)


def stacked(head):
    z = pd.concat([pd.read_csv(E/(tag+"Extent78_profiles.csv")) for tag in ("rr","dual")])
    d = z[z.tag.isin(["rrSlit","rrMarch","rrOuter"])&z.target.isin([BLUE,RED])&(z.tr>=.85)].copy()
    d["velocity"] = d.v+C*np.log(d.target*head/1.e4)
    split = C*np.log(np.sqrt(BLUE*RED)*head/1.e4)
    d = d[(d.target==BLUE)==(d.velocity<split)]
    d["x"] = 4.*np.round(d.velocity/4.)
    keys = ["component","civil","x"]
    return d.groupby(keys)[["residual","lab","narrow","pressure"]].median().reset_index()


def plot(day):
    head = pd.read_csv(E/"bandheads.csv").query("order==78").iloc[0]["head"]
    samples = stacked(head)
    v = C*np.log(np.array([BLUE,RED])*head/1.e4)
    fig,axes = plt.subplots(2,2,figsize=(9,5.9),layout="constrained",
                            gridspec_kw={"height_ratios":[1.2,1.]})
    for ax,c in zip(axes[0],"AB"):
        z = samples[samples.component==c].groupby("x")
        n = z.size()
        a = z.median(numeric_only=True).loc[n>=8]
        x = a.index
        lo,hi = [z.residual.quantile(f).loc[x] for f in [.25,.75]]
        ax.fill_between(x,lo,hi,color="#d5e6ec")
        ax.axhline(0,color=".5",lw=.6)
        for pos in v:
            ax.axvline(pos,color=".5",lw=.8,ls=":")
        ax.plot(x,a.residual,color="#1c4e63",lw=1.7,label="Residual")
        ax.plot(x,a.lab,color="#bb4c21",lw=1.7,label="Mixing")
        ax.plot(x,a.narrow,color="#686053",ls="--",label="Narrowing")
        ax.set(title=f"Luhman 16{c}",xlim=(-71,101),xlabel="Velocity from CO 2–0 head (km/s)")
        ax.grid(axis="y",alpha=.16)
    axes[0,0].set_ylabel("Normalized flux difference")
    axes[0,0].legend(ncol=3,fontsize=8,frameon=False)
    for ax,label,tag in zip(axes[1],["Mixed and resolved spectra","Resolved 2018 spectra"],
                            ["rrFree78","dualFree78"]):
        z = day.query("source==@tag and window=='both'").pivot(index="civil",columns="scenario",values="projected")
        x = np.arange(1,len(z)+1)
        ax.axhline(0,color=".45",lw=.7)
        ax.vlines(x,z.combined,z.reference,color=".70",lw=.8)
        ax.scatter(x,z.reference,s=17,color="#1c4e63",label="Reference")
        ax.scatter(x,z.combined,s=19,marker="D",color="#bb4c21",label="Seven free modes")
        ax.set(title=label,xlabel="Observing date index",xticks=x[::3])
    axes[1,0].set_ylabel("Median projected gain")
    axes[1,1].legend(fontsize=8,frameon=False)
    for ax in axes.ravel():
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig("co_lobes.pdf",metadata={"CreationDate":None})


if __name__=="__main__":
    day = pd.concat(checks())
    day.to_csv("co_dates.csv",index=False,float_format="%.10g")
    print(day.query("window=='both'").groupby(["source","scenario"]).projected.agg(
        ["size","median",lambda a:(a>0).sum()]))
    plot(day)
