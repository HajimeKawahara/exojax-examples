"""Count fixed-response comparisons on common orders, masks and sources."""

from pathlib import Path

import pandas as pd

E = Path("mceg/evidence")


def overlap():
    d = pd.concat([pd.read_csv(E/f"pair{k}.csv") for k in ("Spring","March","Outer","Slit")])
    d["source"] = d.tag.eq("rrSlit").map({True:"slit",False:"primary"})
    for (source,cut),g in d.groupby(["source","cut"]):
        by = ["civil","method"]
        fit = g.drop_duplicates(["file","method"]).groupby(by)[["train","other"]].median()
        choose = fit.train.unstack().idxmin(axis=1)
        held = fit.other.unstack().idxmin(axis=1)
        keep = g[(g.blue>=2)&(g.core>=2)]
        matched = keep[keep.method==keep.civil.map(choose)].assign(method="selected")
        for (how,degree,proposal),s in pd.concat([keep,matched]).groupby(["method","degree","proposal"]):
            a = s.groupby(["civil","order"]).gain.median().unstack()
            assert a.notna().all().all()
            yield dict(source=source,cut=cut,method=how,degree=degree,proposal=proposal,
                       validation=len(held),best=(held==choose).sum() if how=="selected" else (held==how).sum(),
                       dates=len(a),order81=(a[81]>0).sum(),order82=(a[82]>0).sum(),
                       both=(a>0).all(axis=1).sum(),sum_positive=(a.sum(axis=1)>0).sum(),
                       gain81=a[81].median(),gain82=a[82].median())


def sequence():
    d = pd.concat([pd.read_csv(E/f"seqLab{k}.csv") for k in (81,82)])
    d = d[~d.name.isin(["A","B"])]
    for cat,g in d.groupby("methane"):
        for sample,s in [("all",g),("core",g[g.residual.notna()])]:
            for k,a in s.groupby("proposal"):
                if k in ("peak","rest","old"):
                    continue
                # The response is zero at the current CoYuTe positions.
                def gains(d):
                    return d.pivot(index="name",columns="order",values="gain")
                z = -gains(a) if k=="omit" else gains(a)-gains(s[s.proposal=="old"])
                q = z.dropna()
                yield dict(methane=cat,sample=sample,proposal=k if k!="omit" else "current_over_omit",
                    n81=z[81].count(),n82=z[82].count(),wins81=(z[81]>0).sum(),wins82=(z[82]>0).sum(),
                    n=len(q),both=(q>0).all(axis=1).sum(),sum_positive=(q.sum(axis=1)>0).sum())


if __name__=="__main__":
    for name,rows in [("ammonia_overlap",overlap()),("ammonia_sequence",sequence())]:
        pd.DataFrame(rows).to_csv(name+".csv",index=False,float_format="%.9g")
