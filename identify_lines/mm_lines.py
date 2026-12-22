"""Check the assignment of MM blocks and the effect of revised state positions."""

import sys

import numpy as np
import pandas as pd

from check_atlas import C
from hotparts import DIR,LISTS,strengths


def alternatives(d,rel):
    u,l = d.u.values-1,d.l.values-1
    for key in ("old","calc"):
        e = rel[key]
        d[key] = e[u]-e[l]
        d[key+"_el"] = e[l]
    d["old_unc"] = np.hypot(rel["old_unc"][u],rel["old_unc"][l])
    d["marvel"] = rel["marvel"][u]&rel["marvel"][l]
    return d


def check(name,blocks):
    rel = dict(np.load("data/mm_rel.npz"))
    pf = np.loadtxt(DIR/(LISTS["CH4"]+".pf"),usecols=[0,1],unpack=True)
    sites = pd.read_csv("mceg/evidence/open.csv")
    summary,lines = [],[]
    for b in blocks:
        d = alternatives(pd.DataFrame(dict(np.load(f"data/CH4_{b}.npz"))),rel)
        s = strengths(1300.,d.A.values,d.g.values,d.nu.values,d.el.values,pf)
        for label in ("nu","old","calc"):
            v = d[label].values
            assert np.all(np.isfinite(v)&(v>0.))
            outside = (v<b*100)|(v>=(b+1)*100)
            dv = abs(C*np.log(d.nu.values/v))
            summary.append(dict(block=b,version=label,lines=len(v),low=v.min(),high=v.max(),
                        outside=outside.sum(),fraction=s[outside].sum()/s.sum(),
                        shifted3=s[dv>3].sum()/s.sum(),shifted10=s[dv>10].sum()/s.sum(),
                        reversed=(np.diff(v)<-1.e-6).sum()))
        for t in sites.target:
            nu = 1.e4/t
            if not b*100-10<=nu<=(b+1)*100+10:
                continue
            select = (abs(d.nu-nu)<nu*70/C)|(abs(d.old-nu)<nu*70/C)
            local = d[select].assign(target=t,S1300=s[select])
            lines.append(local.nlargest(60,"S1300"))
    table = pd.DataFrame(summary)
    print(table.to_string(index=False))
    table.to_csv(name+"_blocks.csv",index=False,float_format="%.11g")
    pd.concat(lines).to_csv(name+"_lines.csv",index=False,float_format="%.12g")


if __name__=="__main__":
    check(sys.argv[1],list(map(int,sys.argv[2:])))
