"""Predict all five 351571 profiles, including controls on position and strength."""

import sys

import numpy as np
import pandas as pd

from crowding import local_modes
from source_library import make

LEVEL = 351571
SHIFTS = dict(unchanged=0.,atlas=-.16,proposal=-.24,column=-.32,reverse=.24)


def test(o,d,parts):
    lower = dict(zip(d.l,d.dl))
    lines = o.lines[o.lines.u==LEVEL]
    selected = lines[lines.l.isin(lower)]
    assert len(selected)==len(d)
    out = {}
    for name,shift in SHIFTS.items():
        y = o.level_response(lower|{LEVEL:shift})
        out[name] = y
        if name!="unchanged":
            continue
        # Change the selected strengths after applying the lower corrections.
        dl = selected.l.map(lower)
        absorption = o.absorption(selected.assign(nu=selected.nu-dl,el=selected.el+dl))
        others = o.lines[o.lines.u.isin(lower)|o.lines.l.isin(lower)]
        du,dl = [others[k].map(lower).fillna(0.) for k in ("u","l")]
        delta = o.absorption(others.assign(nu=others.nu+du-dl,el=others.el+dl))-o.absorption(others)
        np.testing.assert_allclose(o.response(delta),y,atol=1.e-9)
        for tag,a in [("omit",-1.),("half",-.5),("strong",.5)]:
            out[tag] = o.response(delta+a*absorption)
    modes = [local_modes(o,(r.center,LEVEL,r.l))[0] for r in d.itertuples()]
    modes.extend(o.response(.5*p) for p in parts)
    a = np.column_stack(modes)
    u,s,_ = np.linalg.svd(a,full_matrices=False)
    keep = s>1.e-6*s[0]
    assert np.linalg.norm(s[~keep])<1.e-5*np.linalg.norm(s)
    out.update({"blend_"+str(i):u[:,i]*s[i] for i in np.flatnonzero(keep)})
    return out


if __name__=="__main__":
    name,m = sys.argv[1],int(sys.argv[2])
    d = pd.read_csv("mceg/evidence/unlinked_lines.csv")
    d = d[d.preferred&(d.u==LEVEL)&(d.order==m)].copy()
    d["center"] = np.where(d.search,d.target,1.e4/(d.nu-d.dl-.12))
    assert len(d)>0
    d.to_csv(name+"_sites.csv",index=False,float_format="%.13g")
    methane = {103:"MMfull",86:"HITEMP"}.get(m,"inline")
    make(name,m,methane,"NHfull" if m in (86,103) else None,
         lambda o,r,parts:test(o,d,parts),holdout=d.center.to_numpy())
