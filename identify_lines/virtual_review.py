"""Compare position, omission and strength in individual comparison stars."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

E = Path("mceg/evidence")
SETS = [(2300,"Cool","#4477aa"),(2600,"Star","#007766"),(3200,"Hot","#bb5533")]
MAIN = [(282830,263933),(289313,258019),(307804,339360)]


def table():
    for temp,tag,color in SETS:
        def read(prefix):
            name = "virt"+prefix+(tag if tag!="Star" or not prefix else "")
            d = pd.read_csv(E/(name+"_scores.csv"))
            return d[~d.star.str.startswith("J_spot")]
        scan,comparison = read(""),read("Drop")
        for (u,l),data in comparison.groupby(["u","l"]):
            z = scan[(scan.u==u)&(scan.l==l)]
            def scores(d):
                return d.groupby(["star","variant"]).gain.median().unstack()
            g = scores(data)
            check = scores(z)[["unchanged","reverse","proposal"]]
            np.testing.assert_allclose(g[check.columns],check,rtol=1.e-6,atol=1.e-6)
            steps = z[z.variant.str.startswith("step")].groupby(["star","delta"]).gain.median().unstack()
            assert g.index.equals(steps.index)
            best = g[["unchanged","unchanged_half","unchanged_strong","unchanged_omit"]].max(axis=1)
            rows = g.assign(temp=temp,u=u,l=l,target=z.target.iloc[0],
                            best_shift=steps.idxmax(axis=1),
                            vs_original=g.proposal-g.unchanged,
                            vs_reverse=g.proposal-g.reverse,
                            vs_omit=g.proposal-g.proposal_omit,
                            vs_best=g.proposal-best)
            delta = data.loc[data.variant=="proposal","delta"].iloc[0]
            yield rows.reset_index(),steps.sub(g.unchanged,axis=0),delta,color


def run():
    fig,axes = plt.subplots(1,3,figsize=(10,3.3),layout="constrained")
    records = []
    for rows,scan,delta,color in table():
        records.append(rows)
        r = rows.iloc[0]
        if (r.u,r.l) not in MAIN:
            continue
        ax = axes[MAIN.index((r.u,r.l))]
        med = scan.median()
        ax.plot(med.index,med,color=color,label=f"{int(r.temp)} K")
        if r.temp==2600:
            ax.set_title(f"{r.target:.6f} µm   ·   {len(rows)} stars\n{int(r.u)} ← {int(r.l)}",fontsize=10)
            ax.axvline(delta,color="#333333",ls="--",lw=1.2,label="W2024")
            ax.axhline(0,color=".6",lw=.8)
            ax.axhline((rows.proposal_omit-rows.unchanged).median(),color=color,
                       ls=":",label="Line removed at 2600 K")
            ax.set_xlim(-.4,.4)
            ax.set_xticks([-.4,-.2,0,.2,.4])
    axes[0].set_ylabel("Median projected gain per star")
    fig.supxlabel("Upper energy shift from POKAZATEL (cm⁻¹)",fontsize=10)
    h,labels = axes[0].get_legend_handles_labels()
    order = [0,1,4,2,3]
    fig.legend([h[i] for i in order],[labels[i] for i in order],ncol=5,frameon=False,
               fontsize=9,loc="outside upper center")
    fig.savefig("virtual_scan.pdf")
    d = pd.concat(records,ignore_index=True)
    d.to_csv("virtual_review.csv",index=False,float_format="%.10g")
    print(d.groupby(["u","l","temp"])[["vs_original","vs_reverse","vs_omit","vs_best"]].agg(
        ["size",lambda x:(x>0).sum(),"median"]).round(2).to_string())


if __name__=="__main__":
    run()
