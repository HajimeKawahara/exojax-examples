"""Compute paired gains before grouping exposures by date or detector trace."""

import sys

import pandas as pd


def results(name,base):
    a = pd.read_csv("mceg/evidence/"+name+"_scores.csv")
    if name.startswith("eso"):
        a = a.query("power==60000 and method=='dual'")
        keys = ["frame","component"]
    else:
        keys = ["civil","file","component"]
    for (site,cut),d in a.query("central>=2 and scale==1").groupby(["target","cut"]):
        b = d.pivot(index=keys,columns="proposal",values=["projected","change","obs","q"])
        assert not b.isna().any().any()
        for k in b.projected.columns:
            ref = "native" if k==base or base=="native" else base
            def delta(f):
                return f[k] if ref=="native" else f[k]-f[ref]
            y = pd.DataFrame(dict(gain=delta(b.projected),change=delta(b.change),q=b.q[k],
                                 residual=b.obs[k]-(0. if ref=="native" else b.change[ref])))
            if "civil" in keys:
                y = y.groupby("civil").median()
            yield dict(source=name,target=site,cut=cut,variant=k,baseline=ref,n=len(y),
                       wins=(y.gain>0.).sum(),gain=y.gain.median(),change=y.change.median(),
                       residual=y.residual.median(),q_native=y.q.median())


if __name__=="__main__":
    output,base,*names = sys.argv[1:]
    table = pd.DataFrame(row for name in names for row in results(name,base))
    table.to_csv(output,index=False,float_format="%.10g")
    print(table.groupby(["source","cut"]).n.max().unstack())
