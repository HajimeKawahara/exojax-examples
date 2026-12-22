"""Compare laboratory positions and relative strengths in the joined NH3 orders."""

import sys

import numpy as np
import pandas as pd

from ammonia_transfer import UPPER,family
from model import Order
from rr_science import C,E,SITE,rotate
from trace_fit import PPM,install,trace
from trace_opacity import absorption


def build(name,c):
    star = dict(np.load(f"data/nhAlt_{c}.npz"))
    p = pd.read_csv(E/"commonFull_joint.csv").query("component==@c and order==81").iloc[0]
    o = Order(c,81)
    x = np.r_[np.log([p.h2o/5.e-4,p.co/7.e-4,p.pc_bar/4.]),np.zeros(4),
              np.log([p.nh3,p.ch4]/PPM)]
    install(o,x,[trace(o,k)["full"] for k in ("NH3","MMfull")])
    grid = rotate(o)
    window = abs(star["grid"]-C*np.log(SITE))<95.
    def join(f):
        return np.interp(star["grid"],grid,f)
    current = star["flux"]+star["updated"]
    o.p[4] = np.log(np.median((current/join(o.observe(o.flux,o.p)))[window]))
    np.testing.assert_allclose(join(o.observe(o.flux,o.p))[window],current[window],atol=2.e-7)
    d = family().merge(pd.read_csv(E/"lab_lines.csv")[["u","l","direct","ratio"]],
                       on=["u","l"],validate="1:1")
    assert len(d)==6
    old = d.assign(nu=d.old,el=d.old_el)
    def tau(lines):
        return p.nh3*1.e-6*absorption(o,"NH3",lines)
    new = tau(d)
    start = o.response(tau(old)-new)
    np.testing.assert_allclose(join(start),-star["updated"],atol=2.e-8)
    out = {k:star[k] for k in ("grid","flux","updated","move_pair","move_others","hitran")}
    for k,y in star.items():
        if k.startswith(("water","blend_")) or k in ("nh3","methane"):
            out["blend_"+k] = y
    def response(k,lines):
        out[k] = join(o.response(tau(lines)-new)-start)
    # Apply room-temperature intensity ratios as a sensitivity test on A.
    lab = d.assign(nu=d.direct,A=d.A*d.ratio)
    response("strength",old.assign(A=lab.A))
    response("position",d.assign(nu=d.direct))
    response("lab",lab)
    pair = d.u.isin(UPPER[:2])
    for label,q in [("lab_pair",pair),("lab_others",~pair)]:
        response(label,pd.concat([lab[q],old[~q]]))
    # Use no primary wavenumbers in this prediction.
    alt = pd.read_csv(E/"lab_checks.csv").groupby("u").predicted.median()
    response("branches",d.assign(nu=d.u.map(alt)))
    np.savez_compressed(f"{name}_{c}.npz",**out)
    print(c,len(out),max(abs(out["lab"]-out["hitran"])),flush=True)


if __name__=="__main__":
    for c in "AB":
        build(sys.argv[1],c)
