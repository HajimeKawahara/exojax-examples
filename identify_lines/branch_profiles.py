"""Resolve offset absorption from the rest component in A and B."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from offset_test import E, check, data, read_order


def project(z,spin,peak,changes):
    # OrthRAMP's matched area is linear in the residual at fixed covariance.
    z = z.sort_values("v")
    base = list(check(z,spin,peak))
    for key in changes:
        a = z.drop(columns="no_ch4").assign(residual=z[key])
        for b,r in zip(base,check(a,spin,peak),strict=True):
            assert (r["location"],r["conditional"],r["q"])==(b["location"],b["conditional"],b["q"])
            b[key] = r["area"]
    return base


def summary(d,keys):
    z = d[d.tr>=.85].copy()
    z["bin"] = np.round(z.v/4.)*4.
    a = z.groupby(["civil","file","bin"])[keys].median()
    b = a.groupby(["civil","bin"]).median()
    return b.groupby("bin").median(),b.residual.groupby("bin").quantile([.25,.75]).unstack()


def run():
    fig,axes = plt.subplots(2,2,sharex=True,figsize=(9,6.3),layout="constrained")
    peaks = pd.read_csv(E/"shared_peaks.csv").dropna(subset="p_search")
    out = []
    for row,(m,t,edits,labels) in enumerate([
        (76,2.34201,["weaken","narrow"],["Lower intensity","Smaller width"]),
        (83,2.14736,["triple","local"],["Double three lines","Double all 52"])]):
        peak, = peaks.loc[peaks.target==t,"v"]
        samples = {}
        for prefix in (["dual","rr","eso"] if m==76 else ["dual","near","row","rr","eso"]):
            name = prefix+"Exact"+str(m)
            samples[prefix] = data(name,t)
            for (_,c),z in samples[prefix].groupby(["file","component"]):
                for r in project(z,read_order(c,m)[-2],peak,edits):
                    out.append(dict(target=t,sample=name,peak=peak,**r))
        d = pd.concat([samples["dual" if m==76 else "near"],samples["rr"]])
        for ax,c in zip(axes[row],"AB"):
            b,q = summary(d[d.component==c],["residual",*edits])
            e,_ = summary(samples["eso"].query("component==@c"),["residual"])
            ax.axhline(0,color="#b4bec5",lw=.8)
            ax.axvline(peak,color="#515d64",lw=.9,ls=":")
            ax.fill_between(q.index,100*q[.25],100*q[.75],color="#cedde4",alpha=.7)
            ax.plot(b.index,100*b.residual,"o-",color="#102e40",ms=3,lw=1.2,label="IGRINS")
            ax.plot(e.index,100*e.residual,".-",color="#777370",ms=3,lw=.9,label="CRIRES+")
            for key,label,color in zip(edits,labels,["#008478","#c14a20"]):
                ax.plot(b.index,100*b[key],color=color,lw=2,label=label)
            ax.set(xlim=(-55,55),title=f"Luhman 16{c}   /   {t:.5f} µm")
            if c=="A":
                ax.set_ylabel("Residual or change × 100")
            if row:
                ax.set_xlabel("Velocity relative to Table 4 (km/s)")
            ax.spines[["right","top"]].set_visible(False)
        axes[row,0].legend(ncol=2,fontsize=8,loc="upper center",bbox_to_anchor=(1.07,-.17-.09*row),
                           frameon=False)
    fig.savefig("branch_profiles.pdf")
    pd.DataFrame(out).to_csv("branch_areas.csv",index=False,float_format="%.10g")


if __name__=="__main__":
    run()
