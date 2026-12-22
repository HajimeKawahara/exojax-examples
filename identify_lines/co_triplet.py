"""Predict the three overlapping CO second overtones in order 110."""

import sys

import numpy as np
import pandas as pd

from catalog import CO,carbon_monoxide
from opacity import xs
from thermal_sequence import C,E,data,model,opacity,test

SITE = 1.62739


def lines():
    d = carbon_monoxide()
    v = np.loadtxt(CO+".states.bz2",usecols=4,dtype=int)
    d = d.assign(vu=v[d.u-1],vl=v[d.l-1])
    group = []
    for vl,j,step in [(1,25,-1),(2,11,-1),(3,9,1)]:
        g = d[(d.vl==vl)&(d.vu==vl+3)&(d.ju-d.jl==step)&(abs(d.jl-j)<=1)]
        assert len(g)==3
        group.append(g.assign(member=g.jl-j))
    z = pd.concat(group)
    z["v"] = C*np.log(1.e4/z.nu/SITE)
    assert (abs(z.v[z.member==0])<7.).all() and (abs(z.v[z.member!=0])>100.).all()
    return z


def predict(d):
    sites = pd.DataFrame(dict(target=np.r_[SITE,1.e4/d[d.member!=0].nu]))
    sites["v"] = sites["v0"] = sites["v1"] = 0.
    guard = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target,
                            sites.target])
    stars = pd.read_csv(E/"thermal_fits.csv").query("order==110").set_index("name")
    sample = list(data(110,"seqFe"))
    for temp in sorted(stars.common.unique()):
        o,_,gases,edits = model(110,temp)
        b = o.bg
        def depth(table):
            return 4.e-4*o.units*xs(o.grid,table,CO,b["temp"],b["pressure"])
        co = 4.e-4*b["co"]
        parts = {"band"+str(k):depth(g) for k,g in d.groupby("vu")}
        local = depth(d[d.member==0])
        np.testing.assert_allclose(sum(parts.values()),depth(d),rtol=1.e-9)
        assert (co-sum(parts.values())).min()>-1.e-9
        minor = 4.e-4*opacity(o,"13C-16O")/74.
        for label in ("HITEMP","MM"):
            g = gases.copy()
            if label=="MM":
                g["ch4"] = gases["ch4"]+edits["MM"][1]
            for free in (False,True):
                fixed = b["cia"] if free else b["cia"]+co+minor
                variants = {}
                if free:
                    g["co"] = co+minor
                    variants = {"no_"+k:("co",-a) for k,a in parts.items()}
                    variants.update(omit=("co",-local),double=("co",local),no_co=("co",-co),
                                    no_minor=("co",-minor),no_group=("co",-sum(parts.values())))
                bank = o,fixed,g,variants
                for args in sample:
                    name = args[0]
                    if stars.at[name,"common"]!=temp:
                        continue
                    for r in test(bank,110,temp,sites,guard,*args):
                        if r["proposal"]!="peak":
                            yield dict(methane=label,free=free,**r)


if __name__=="__main__":
    name = sys.argv[1]
    d = lines()
    d.to_csv("co_triplet_lines.csv",index=False,float_format="%.10g")
    s = pd.DataFrame(predict(d))
    s.to_csv(name+".csv",index=False,float_format="%.10g")
    print(s[(s.target==SITE)&(s.proposal=="rest")].groupby(["methane","free"]).residual.describe())
