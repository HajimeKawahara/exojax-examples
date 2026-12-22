"""Test the same term corrections on different transitions and spectra."""

import sys

import numpy as np
import pandas as pd

from crowding import local_modes
from source_library import local,make

# Level, lower level, nominal wavelength. Order 87 contains
# the disputed K-band partner of 282830 and another line of 227978.
SITES = {87:[(282830,313757,2.0574958),(227978,245884,2.0561903)],
         99:[(282830,289266,1.8071012)],100:[(227978,198192,1.783361)],
         102:[(282830,263933,1.75665)],110:[(227978,245878,1.62739)],
         120:[(227978,245876,1.500935)]}
GRID = [.09,.0,-.045,-.0895,-.115,-.14,-.1680553084,-.20,-.24,-.28,-.32,-.40]


def scan(o,record,parts):
    out = local(o,record,parts)
    net = pd.read_csv("mceg/evidence/network.csv",index_col="level")
    for upper,lower,t in SITES[o.m]:
        line = o.lines[(o.lines.u==upper)&(o.lines.l==lower)]
        assert len(line)==1 and abs(1.e4/line.nu.item()-t)<.0001
        assert net.loc[lower,"n"]>=30 and net.loc[lower,"unc"]<.001
        if (o.m==87 and upper==227978) or o.m==99:
            modes,_ = local_modes(o,(t,upper,lower))
            out.update({f"blend_{upper}_{k}":a for k,a in enumerate(modes.T)})
        for k,delta in enumerate(GRID):
            levels = {upper:delta,lower:net.loc[lower,"delta"]}
            out[f"e{upper}_{k}"] = o.level_response(levels)
    return out


if __name__=="__main__":
    tag,m,ch4,nh3 = sys.argv[1:]
    m = int(m)
    make(tag,m,ch4,None if nh3=="0" else nh3,scan,ch4=="MMfull",[t for u,l,t in SITES[m]])
