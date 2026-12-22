"""Revisit rejected assignments to three singly constrained W2024 levels."""

from pathlib import Path

import numpy as np
import pandas as pd

from catalog import BASE, partition, states, strengths

LEVELS = [282830,289313,307804]
E = Path("mceg/evidence")


def pairs(edges):
    # Compare the two K sunspot lists on transitions with the same labels.
    source = edges.tag.str.split(".",regex=False).str[0]
    old,new = [edges[source==s] for s in ("00ZoPoTeSh_S2","08ZoShOvPo")]
    matched = old.merge(new,on=["u","l"],suffixes=("_old","_new"))
    matched["difference"] = abs(matched.signed_nu_old.abs()-matched.signed_nu_new.abs())
    return matched.sort_values("difference").drop_duplicates(["u","l"])


def assignments(edges,overlap):
    z = states()
    e,w = z["pok"],z["w24"]
    alternate = edges[(edges.signed_nu>0)&~edges.tag.str.startswith("24virt")]
    for i in LEVELS:
        related = edges[(edges.u==i)|(edges.l==i)]
        assert (related.signed_nu>0).sum()==1
        for r in related.itertuples():
            other,sign = (r.l,1) if r.u==i else (r.u,-1)
            nu = abs(r.signed_nu)
            shift = w[other]+sign*nu-e[i]
            matches = alternate[abs(alternate.signed_nu-nu)<=.00001]
            same = overlap[(overlap.u==r.u)&(overlap.l==r.l)&(overlap.difference<=.00001)]
            link = r.tag.startswith("24virt")
            assert link==(r.signed_nu>0) and np.isfinite(shift)
            if link:
                assert abs(shift-(w[i]-e[i]))<.00001
            yield dict(level=i,other=other,tag=r.tag,virtual=link,nu=nu,initial=r.input,
                       adjusted=r.adjusted,shift=shift,w24=w[i]-e[i],difference=shift-(w[i]-e[i]),
                       repeated_spot=r.tag in np.r_[same.tag_old,same.tag_new],
                       alternate=" ".join(matches.tag))


def predictions():
    z = states()
    e,w = z["pok"],z["w24"]
    pf = partition(BASE)
    for path in sorted(Path("data").glob("water??.npz")):
        with np.load(path) as f:
            u,l,a = f["u"],f["l"],f["A"]
        keep = np.isin(u,LEVELS)&np.isfinite(w[l])
        if not keep.any():
            continue
        u,l,a = u[keep],l[keep],a[keep]
        d = pd.DataFrame(dict(u=u,l=l,A=a,pok=e[u]-e[l],w24=w[u]-w[l],lower_n=z["nlab"][l],
                              lower_unc=z["werr"][l]))
        for t in (1100,1500,2500,3200):
            d[f"s{t}"] = strengths(t,a,z["g"][u],d.pok.values,e[l],pf)
        yield d


if __name__=="__main__":
    edges = pd.read_csv("data/edges.dat")
    overlap = pairs(edges)
    lines = pd.concat(predictions()).sort_values(["u","s1500"],ascending=[True,False])
    audit = pd.DataFrame(assignments(edges,overlap))
    values = overlap.difference<=.00001
    print("Repeated sunspot positions",values.sum(),len(values))
    print(audit.groupby("level")[["virtual","repeated_spot"]].sum())
    print(lines.groupby("u").head(3).round({"pok":6,"w24":6}).to_string(index=False))
    for stem,d in [("virtual_edges",audit),("virtual_repeat",overlap),("virtual_lines",lines)]:
        d.to_csv(stem+".csv",index=False,float_format="%.13g")
