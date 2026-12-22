"""Transfer the 2025 CO rates and positions into the order 110 solution."""

import sys

import numpy as np
import pandas as pd

from opacity import CO,xs
from source_library import local,make,trace


def changes(o,record,parts):
    b = o.bg
    def depth(g):
        return record["co"]*o.units*xs(o.grid,g,CO,b["temp"],b["pressure"],b["h2"],b["wings"])
    a = pd.read_csv("mceg/evidence/co_update.csv")
    d = a[a.nu.between(o.grid[0]-15.,o.grid[-1]+15.)].copy()
    # This background uses Li2015 column 4. The wider K slab uses level differences.
    d["nu"] = d.stored
    baseline = depth(d)
    np.testing.assert_allclose(baseline,record["co"]*b["co"],rtol=2.e-5,atol=1.e-8)
    out = local(o,record,parts)
    methane = record["ch4"]*trace(o,"HITEMP")["full"]-parts[1]
    for tag,g in [("all",d),("near",d.merge(lines[["u","l"]],validate="1:1"))]:
        if tag=="near":
            assert len(g)==9
        original = depth(g)
        position = g.assign(nu=g.position,el=g.energy)
        change = depth(position.assign(A=g.rate))-original
        out[tag+"_rate"] = o.response(depth(g.assign(A=g.rate))-original)
        out[tag+"_position"] = o.response(depth(position)-original)
        out[tag+"_full"] = o.response(change)
        out[tag+"_hot"] = o.response(methane+change)
    return out


if __name__=="__main__":
    lines = pd.read_csv("mceg/evidence/co_triplet_lines.csv")
    make(sys.argv[1],110,"MMfull","NHfull",changes,True,1.e4/lines.nu.to_numpy())
