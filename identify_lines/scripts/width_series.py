"""Test linked H2O pressure widths with controls selected by rotational labels."""

import sys

import numpy as np
import pandas as pd

from alternatives import change
from catalog import C,states
from opacity import water_lines
from source_library import make

TARGET = {137511:2.34201,203761:2.34465,153283:2.32392,209783:2.24378,227941:1.73535}


def series(m):
    x = np.load(f"data/op_A{m}.npz")["grid"]
    d = water_lines(x,1.e-24)
    q = states()["labels"]
    u,l = q[d.u],q[d.l]
    if m>=100:
        pick = (l[:,4]==10)&np.all((u-l)==[0,1,1,1,0,1],axis=1)
    else:
        pick = np.isin(l[:,4],[1,2,4,5])&np.all((u-l)==[0,0,1,1,2,-1],axis=1)
        pick &= (l[:,4]+l[:,5]-l[:,3])==(l[:,4]==2)
    d = d.assign(ka=l[:,4])[pick&np.all(l[:,:3]==0,axis=1)].copy()
    d["center"] = 1.e4/d.nu
    d["site"] = 0.
    reserved = list(pd.read_csv("table4.csv").rest_um)
    # Select one velocity window per multiplet. Keep both spin components.
    for r in d.sort_values("S",ascending=False).itertuples():
        target = TARGET.get(r.u)
        if target is None and (r.S<1.e-23 or min(abs(C*np.log(r.center/np.asarray(reserved))))<120.):
            continue
        if min(C*np.log([r.nu/x[0],x[-1]/r.nu]))<145.:
            continue
        t = target or r.center
        d.loc[abs(C*np.log(d.center/r.center))<4.,"site"] = t
        reserved.append(t)
    return d[d.site>0]


def responses(o,lines):
    d = o.lines.merge(lines[["u","l"]],on=["u","l"],validate="1:1")
    assert len(d)==len(lines)
    tau = o.absorption(d)
    out = {}
    for kind,steps in [("width",[50,75,125,150,200]),("strength",[70,85,115,130])]:
        for k in steps:
            out[kind+str(k)] = o.response(change(o,d,kind,k*.01,tau))
    return out


if __name__=="__main__":
    name,m,gas = sys.argv[1:]
    m = int(m)
    d = series(m)
    assert len(d)
    d.to_csv(name+"_lines.csv",index=False,float_format="%.12g")
    make(name,m,gas,"NHfull",lambda o,p,g:responses(o,d),holdout=d.site.unique())
