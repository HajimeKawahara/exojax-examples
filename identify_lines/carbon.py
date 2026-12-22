"""Propagate the CO 4thplus X–X list through the same ExoJAX atmosphere as Li2015."""

import numpy as np
import pandas as pd

from catalog import CO, carbon_monoxide, partition, strengths
from check_atlas import C
from model import Order
from opacity import MASS, xs
from profiles import velocity

NEW = "data/12C-16O__4thplus"
MASS[NEW] = MASS[CO]


def lists():
    base = NEW.replace("data/","data/exomol/")
    s = pd.read_csv(base+".states.bz2",sep=r"\s+",header=None)
    assert np.array_equal(s[0],1+np.arange(len(s)))
    u,l,a,col = np.loadtxt(base+".trans.bz2",unpack=True)
    u,l = u.astype(int)-1,l.astype(int)-1
    ground = s[8].values=="X(1Sigma+)"
    take = ground[u]&ground[l]&(col>=4000)&(col<=6800)
    u,l,a,col = u[take],l[take],a[take],col[take]
    d = pd.DataFrame(dict(u=u+1,l=l+1,A=a,col=col,nu=s[1].values[u]-s[1].values[l],
        el=s[1].values[l],g=s[2].values[u],ju=s[3].values[u],jl=s[3].values[l],
        vu=s[9].values[u],vl=s[9].values[l],du=s[4].values[u],dl=s[4].values[l],
        upper=s[13].values[u],lower=s[13].values[l]))
    d["S"] = strengths(1500.,a,d.g.values,d.nu.values,d.el.values,partition(NEW))
    old = carbon_monoxide()
    v = np.loadtxt(CO+".states.bz2",usecols=4,dtype=int)
    old = old.assign(vu=v[old.u-1],vl=v[old.l-1])
    old = old[old.nu.between(4000,6800)]
    cols = ["vu","vl","ju","jl"]
    match = d.merge(old,on=cols,validate="one_to_one",suffixes=("","_Li"))
    match["dv"] = C*np.log(match.nu_Li/match.nu)
    match["col_dv"] = C*np.log(match.nu/ match.col)
    match["ratio"] = match.S/match.S_Li
    return d,match


def test(o,lines,sites):
    b = o.bg
    keep = lines.nu.between(o.grid[0]-15,o.grid[-1]+15)&(lines.S>=b["cutoff"])
    d = lines[keep]
    original = b["co"]
    factor = np.exp(o.p[1])*7.e-4
    for name,w in [("levels",d.nu),("fourth",d.col)]:
        tau = o.units*xs(o.grid,d.assign(nu=w),NEW,b["temp"],b["pressure"],b["h2"],b["wings"])
        response = o.response((tau-original)*factor)
        for t in sites:
            core = o.mask(t)
            if core.sum()<8:
                continue
            fixed,direct = o.gains(core,response[:,None])
            local = o.whiten(core)
            v = velocity(o.wave,t,o.rv)
            q,_ = np.linalg.qr(local(o.ref[:,None]*np.column_stack([np.ones_like(v),v/50.])))
            project = lambda a:local(a)-q@(q.T@local(a))
            g = project(response)
            center = o.good&(abs(v)<6.)
            yield dict(component=o.component,order=o.m,target=t,position=name,pixels=core.sum(),
                central=center.sum(),peak=np.max(abs(response[core])),
                core=response[center].mean() if center.any() else np.nan,
                observed=(o.y-o.ref)[center].mean() if center.any() else np.nan,
                atlas=fixed[0],direct=direct[0],tilt=g@(2*project(o.y-o.ref)-g),
                tilt_direct=g@(2*project(o.y-o.direct)-g),
                controls=o.gains(o.keep,response[:,None])[1][0])


if __name__=="__main__":
    lines,match = lists()
    match[match.S_Li>1.e-26].to_csv("carbon_lines.csv",index=False,float_format="%.12g")
    targets = pd.read_csv("mceg/evidence/open.csv")
    sites = [(77,2.29393),(100,1.78081),(76,2.352295),(114,1.56890)]
    for k,t in zip(targets.order,targets.target):
        if k in (76,77,78,101,102,103,110):
            sites.append((k,t))
    rows = []
    for m in sorted({k for k,t in sites}):
        subset = [t for k,t in sites if k==m]
        for c in "AB":
            o = Order(c,m,subset)
            rows.extend(test(o,lines,subset))
            print(c,m,len(rows),flush=True)
    pd.DataFrame(rows).to_csv("carbon_update.csv",index=False,float_format="%.10g")
