"""Move the measured NH3 pair together in a rotating disk at fixed abundances."""

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

import bt2_disk
from ammonia_transfer import UPPER, family
from trace_opacity import absorption


def perturb(z,t,p,q):
    a = family()
    b = a[a.u.isin(UPPER[:2])&a.l.isin([1283034,1849838])]
    assert len(b)==2 and b.l.nunique()==2
    o = SimpleNamespace(grid=z["grid"],bg=dict(temp=t.clip(max=2000.),pressure=p,h2=.85),
                        units=z["units"])
    def tau(d,width=1.):
        return q[4]*absorption(o,"NH3",d,width=width)
    now = tau(b)
    modes = dict(drop=-now)
    for i in range(-4,11):
        step = i/4.
        d = b.assign(nu=b.old+step*(b.nu-b.old),el=b.old_el+step*(b.el-b.old_el))
        ref = tau(d)
        modes[f"p{i}"] = ref-now
        modes[f"s{i}"] = 1.2*ref-now
        modes[f"w{i}"] = tau(d,1.3)-now
    return modes


if __name__=="__main__":
    name,component = sys.argv[1:]
    # Reuse the held-out BT2 width corrections and angular integration.
    bt2_disk.ammonia = perturb
    bt2_disk.build(name,81,component,"depth81",np.array([2.18466,2.16681]))
    with np.load(f"{name}_{component}.npz") as d,np.load(f"data/waterBand81_{component}.npz") as ref:
        for base in ("","far_"):
            expected = ref["far"] if base else 0.
            np.testing.assert_allclose(d[base+"p4"],expected,atol=1.e-8)
            for k,old in (("p0","pair_old"),("drop","pair_drop")):
                np.testing.assert_allclose(d[base+k],ref[base+old],atol=1.e-8)
