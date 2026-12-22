"""Find strong out-of-window transitions from water levels lacking a network term."""

from pathlib import Path

import numpy as np
import pandas as pd

from catalog import C,states,water
from check_atlas import read_order

E = Path("mceg/evidence")
REFERENCES = {289313:1.78675,282830:1.75665,153353:1.52085,307804:1.500935}


def gather():
    net = pd.read_csv(E/"network.csv",index_col="level")
    opened = pd.read_csv(E/"open.csv")
    d = pd.concat([water(int(p.stem[-2:]),2.e-24) for p in sorted(Path("data").glob("water??.npz"))])
    d["wave"] = 1.e4/d.nu
    d["anchor"] = d.l.map(net.n).ge(3)&d.l.map(net.unc).lt(.01)
    d = d[d.anchor].copy()
    tags = []
    for x in opened.itertuples():
        q = abs(C*np.log(d.wave/x.target))<=60.
        for u in d.u[q&~d.u.isin(net.index)&(d.S>=3.e-24)].unique():
            tags.append((u,x.target,"unlinked"))
    tags.extend((u,t,"reference") for u,t in REFERENCES.items())
    # Select independent small-shift controls against the same strength range.
    p = d[d.u.map(net.n).ge(12)&d.u.map(net.unc).lt(.003)&(d.du.abs()<=.004)]
    occupied = np.r_[pd.read_csv("table4.csv").rest_um,list(REFERENCES.values())]
    p = p[(abs(C*np.log(p.wave.to_numpy()[:,None]/occupied))>150.).all(axis=1)]
    p = p[p.S.between(4.e-24,4.e-23)&(p.el>2500.)]
    p = p[p.u.duplicated(keep=False)]
    for band in (p[p.wave<1.8],p[p.wave>1.95]):
        taken = []
        for r in band.sort_values("wave").sample(frac=1.,random_state=278).itertuples():
            if r.u in (a[0] for a in tags) or any(abs(C*np.log(r.wave/w))<160. for w in taken):
                continue
            tags.append((r.u,r.wave,"control"))
            taken.append(r.wave)
            if len(taken)==12:
                break
    keys = pd.DataFrame(tags,columns=["u","target","kind"])
    assert keys.u.is_unique
    y = d.merge(keys,on="u",validate="m:1")
    y["v"] = C*np.log(y.wave/y.target)
    y["search"] = abs(y.v)<75.
    y["table4"] = (abs(C*np.log(y.wave.to_numpy()[:,None]/occupied))<150.).any(axis=1)
    z = states()
    y["labels"] = [" ".join(map(str,row)) for row in z["labels"][y.u]]
    y["upper"] = z["pok"][y.u]
    y["unc"] = z["unc"][y.u]
    y["prior"] = y.u.map(net.delta)
    t = pd.read_csv("data/S0022407326000270-mmc1.zip",sep=r"\s+",header=None,index_col=0)
    # Compare approximate labels only if they are unique in the new file.
    t = t[~t.duplicated([6,7,8,3,9,10],keep=False)]
    t = t[t[3].isin(z["labels"][y.u,3])]
    lookup = dict(zip(map(tuple,t[[6,7,8,3,9,10]].to_numpy()),t.index))
    y["id26"] = [lookup.get(tuple(a)) for a in z["labels"][y.u]]
    y["diff26"] = y.id26.map(t[1])-y.upper
    y["type26"] = y.id26.map(t[11])
    y["weight26"] = y.id26.map(t[2])==z["g"][y.u]
    # Select orders on coverage only. Record both in an overlap.
    rows = []
    for m in list(range(72,95))+list(range(99,122)):
        limits = []
        for c in "AB":
            w,_,_,_,_,_,rv = read_order(c,m)
            limits.append(w[[0,-1]]/(1.+rv/C))
        lo,hi = np.max(limits,axis=0)[0],np.min(limits,axis=0)[1]
        edge = np.minimum(C*np.log(y.wave/lo),C*np.log(hi/y.wave))
        rows.append(y.assign(order=m,edge=edge)[edge>0])
    a = pd.concat(rows)
    a["preferred"] = a.groupby(["u","l"]).edge.transform("max")==a.edge
    return a.sort_values(["kind","target","u","order"])


if __name__=="__main__":
    d = gather()
    d.to_csv("unlinked_lines.csv",index=False,float_format="%.13g")
    print(d.groupby("kind").u.nunique())
    print(d[d.preferred].groupby(["kind","search"]).size())
