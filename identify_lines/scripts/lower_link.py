"""Test the water ground-state doublet shared by 1.51877 and 2.24378 microns."""

import sys

import numpy as np

from alternatives import change
from check_atlas import C
from source_library import make

SITES = {77:[2.296696],79:[2.24378],90:[1.980352],99:[1.801200,1.800201,1.802220],
         118:[1.51877],119:[1.51877]}


def responses(o,record,parts):
    a = o.lines
    near = abs(C*np.log(1.e4/a.nu.values[:,None]/SITES[o.m])).min(axis=1)
    selected = a.l.isin([175220,169346])&(near<100.)
    d = a[selected].copy()
    assert set(d.l)=={175220,169346}
    d["offset"] = near[selected]
    d["order"] = o.m
    if o.component=="A":
        d.to_csv(name+"_lines.csv",index=False,float_format="%.12g")
    line = o.absorption(d)
    other = o.absorption(a[(~selected)&(near<70.)])
    out = dict(omit=o.response(-line),weaken=o.response(-.15*line),
               strengthen=o.response(.15*line),others=o.response(-.15*other),
               ortho=o.response(-.15*o.absorption(d[d.l==175220])),
               para=o.response(-.15*o.absorption(d[d.l==169346])))
    for k,f in [("narrow",.75),("wide",1.25)]:
        out[k] = o.response(change(o,d,"width",f,line))
    for j,p in enumerate(parts):
        out[f"blend_{j}"] = o.response(.5*p)
    return out


if __name__=="__main__":
    name,order,methane,ammonia = sys.argv[1:]
    m = int(order)
    make(name,m,methane,ammonia,responses,holdout=SITES[m])
