"""Anchor the L dwarf spectra to order velocities with high correlation."""

import numpy as np
import pandas as pd


def register():
    rows = pd.read_csv("mceg/evidence/analog_orders.csv")
    stars = pd.read_csv("mceg/evidence/analog_archive.csv",index_col="name")
    for name,g in rows.groupby("name"):
        kept = g[(g.n>=300)&(g["corr"]>.5)]
        assert len(kept)>=4
        rv,spin = kept[["rv","spin"]].median()
        k = g[(g.order<99)&(g.n>=300)]
        h = g[g.order==105]
        yield dict(name=name,rv=rv,spin=spin,n=len(kept),orders=" ".join(map(str,kept.order)),
                   catalog=stars.loc[name,"rv"],mad=abs(kept.rv-rv).median(),
                   k=k.rv.median(),h=h.rv.median(),
                   all_rv=g.rv.median(),all_spin=g.spin.median(),
                   max_leave_out=max(abs(kept.drop(i).rv.median()-rv) for i in kept.index))


if __name__=="__main__":
    d = pd.DataFrame(register())
    assert len(d)==19 and np.isfinite(d[["rv","spin"]]).all().all()
    d.to_csv("analog_register.csv",index=False,float_format="%.10g")
    for x in [d.rv-d.catalog,d.h-d.k,d.rv-d.k,d.rv-d.all_rv,d.max_leave_out]:
        print(x.count(),abs(x).median(),abs(x).max())
