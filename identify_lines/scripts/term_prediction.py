"""Predict testable frequencies from four astronomical water displacements."""

import sys

import numpy as np
import pandas as pd

from catalog import states
from r22_links import lines,strength

SHIFTS = {276896:-.14,351571:-.24,282830:-.168055,289313:.324445}


def predictions(b):
    a = lines(b)
    u,l = a.u.isin(SHIFTS),a.l.isin(SHIFTS)
    d = a[u^l].copy()
    d["level"] = d.u.where(u,d.l)
    d["peer"] = d.l.where(u,d.u)
    d["step"] = np.where(u.loc[d.index],1,-1)
    z = states()
    peer = d.peer.to_numpy()
    d["peer_sigma"] = z["werr"][peer]
    d["peer_n"] = z["nlab"][peer]
    d["old"] = d.nu-d.step*(z["w24"][peer]-z["pok"][peer])
    d["new"] = d.old+d.step*d.level.map(SHIFTS)
    d["hot"] = strength(d,3000)
    d["block"] = b
    keep = (d.peer_sigma<.01)&(d.peer_n>=2)&(d.hot>3.e-24)
    return d.loc[keep,["block","u","l","level","peer","step","A","hot","peer_sigma","peer_n","nu","old","new"]]


if __name__=="__main__":
    name,*blocks = sys.argv[1:]
    d = pd.concat(predictions(int(b)) for b in blocks)
    assert not d.duplicated(["u","l"]).any()
    print(d.groupby("level").size())
    d.to_csv(name+".csv",index=False,float_format="%.12g")
