"""Propagate the CO overtone triplet and its six neighbours to A and B."""

import sys

import numpy as np
import pandas as pd

from opacity import CO,xs
from source_library import local,make,trace


def changes(o,record,parts):
    b = o.bg
    def depth(g,width=1.):
        return record["co"]*o.units*xs(o.grid,g,CO,b["temp"],width*b["pressure"],b["h2"],b["wings"])
    group = depth(lines)
    assert (record["co"]*b["co"]-group).min()>-1.e-8
    out = local(o,record,parts)
    out.update(omit=o.response(-group),half=o.response(-.5*group),more=o.response(.5*group),
               narrow=o.response(depth(lines,.75)-group),wide=o.response(depth(lines,1.25)-group))
    for band,g in lines.groupby("vu"):
        out[f"no_band{band}"] = o.response(-depth(g))
    # Recompute the change relative to a second methane background.
    shift = record["ch4"]*trace(o,"HITEMP")["full"]-parts[1]
    for k,f in [("ht_omit",-1.),("ht_more",.5)]:
        out[k] = o.response(shift+f*group)
    return out


if __name__=="__main__":
    lines = pd.read_csv("mceg/evidence/co_triplet_lines.csv")
    assert len(lines)==9
    make(sys.argv[1],110,"MMfull","NHfull",changes,True,1.e4/lines.nu.to_numpy())
