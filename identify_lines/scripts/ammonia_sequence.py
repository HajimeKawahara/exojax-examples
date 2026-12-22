"""Transfer the six laboratory ammonia lines to both overlapping L-dwarf orders."""

import sys

import numpy as np
import pandas as pd

from ammonia_transfer import SITE,UPPER,family
from mm_opacity import weak
from thermal_sequence import E,absorption,data,model,test


def alternatives(m,temp):
    o,fixed,gases,edits = model(m,temp)
    t = o.bg["temp"]
    d = family().merge(pd.read_csv(E/"lab_lines.csv")[["u","l","direct","ratio"]],
                       on=["u","l"],validate="1:1")
    assert len(d)==6
    blocks = range(int((o.grid[0]-9)//100),int((o.grid[-1]+9)//100)+1)
    def background(gas):
        bins,s,_ = weak(blocks,gas)
        return absorption(o,gas,bins,table=lambda u:s(np.clip(u,750.,2000.)))
    methane = gases["ch4"]+edits["MM"][1]+5.e-6*background("CH4")
    o.bg["temp"] = np.minimum(t,2000.)
    gases["nh3"] += 1.e-6*background("NH3")
    def tau(lines):
        return 1.e-6*absorption(o,"NH3",lines)
    current = tau(d)
    old = d.assign(nu=d.old,el=d.old_el)
    lab = d.assign(nu=d.direct,A=d.A*d.ratio)
    pair = d.u.isin(UPPER[:2])
    assert pair.sum()==2
    changes = dict(old=old,lab=lab,position=d.assign(nu=d.direct),
                   strength=old.assign(A=lab.A),pair=pd.concat([lab[pair],old[~pair]]),
                   other=pd.concat([old[pair],lab[~pair]]),omit=d[~pair])
    response = {k:("nh3",tau(v)-current) for k,v in changes.items()}
    o.bg["temp"] = t
    for k,a in [("HITEMP",gases["ch4"]),("MM",methane)]:
        yield k,(o,fixed,dict(gases,ch4=a),response)


def run(m):
    sample = list(data(m,"seqK"))
    fits = pd.read_csv(E/"thermal_fits.csv").query("order==@m").set_index("name")
    targets = pd.DataFrame(dict(target=[SITE],v=0.,v0=0.,v1=0.))
    guard = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target])
    for t in sorted(fits.common.unique()):
        for label,bank in alternatives(m,t):
            for args in sample:
                if fits.at[args[0],"common"]==t:
                    for row in test(bank,m,t,targets,guard,*args):
                        yield dict(methane=label,**row)


if __name__=="__main__":
    name,m = sys.argv[1:]
    a = pd.DataFrame(run(int(m)))
    assert a.methane.nunique()==2 and a.gain.notna().all()
    a.to_csv(name+".csv",index=False,float_format="%.10g")
