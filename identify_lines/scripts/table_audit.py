"""Keep the published feature type and measured sign separate for every order row."""

import numpy as np
import pandas as pd

from check_atlas import C,read_order


def longest(v,ok):
    limits = np.flatnonzero(np.diff(np.r_[0,ok,0])).reshape(-1,2)
    a,b = max(limits,key=lambda p:p[1]-p[0],default=(0,0))
    return b-a,np.median(v[a:b]) if b>a else np.nan


def measure(record,c):
    w,y,e,f,ok,_,rv = read_order(c,record.order)
    v = C*np.log(w/record.rest_um)-C*np.log1p(rv/C)
    resid = y-f
    sigma = np.std(resid[ok])
    core = ok&(abs(v)<=6.)
    d = dict(rv=rv,pixels=core.sum(),sigma=sigma,
             center=resid[core].mean() if core.any() else np.nan,
             edge_nm=1000.*min(w[-1]-record.rest_um*(1.+rv/C),
                               record.rest_um*(1.+rv/C)-w[0]))
    for limit in (1,3):
        for sign,flag in [(1,"pos"),(-1,"neg")]:
            # This is a sensitivity check on the released sampling. Never join
            # points on opposite sides of a bad pixel or cross an order gap.
            use = ok&(abs(v)<=30.)&(sign*resid>limit*sigma)
            name = f"{flag}{limit}"
            d[name],d[name+"_v"] = longest(v,use)
    return {c+"_"+k:value for k,value in d.items()}


if __name__=="__main__":
    d = pd.read_csv("table4.csv")
    a = pd.read_csv("mceg/evidence/identifications.csv")
    assert a[["order","rest_um"]].equals(d[["order","rest_um"]])
    q = pd.DataFrame([{**measure(r,"A"),**measure(r,"B")} for r in d.itertuples()])
    for c in "AB":
        np.testing.assert_allclose(q[c+"_center"],a["raw_"+c],atol=1.e-7,equal_nan=True)
    out = pd.concat([a[["region","count_once"]],d,q],axis=1)
    out.to_csv("table_audit.csv",index=False,float_format="%.9g")
