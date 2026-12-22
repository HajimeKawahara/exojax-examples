"""Compare positions and strengths of six NH3 lines at fixed gas columns."""

import sys

import numpy as np
import pandas as pd

from ammonia_transfer import UPPER,family
from model import Order,updates
from rr_science import C,E,SITE,rotate
from trace_fit import PPM,install,trace
from trace_opacity import absorption


def build(name,c):
    star = dict(np.load(f"data/commonFull_{c}.npz"))
    p = pd.read_csv(E/"commonFull_joint.csv").query("component==@c and order==81").iloc[0]
    o = Order(c,81)
    x = np.r_[np.log([p.h2o/5.e-4,p.co/7.e-4,p.pc_bar/4.]),np.zeros(4),
              np.log([p.nh3,p.ch4]/PPM)]
    install(o,x,[trace(o,k)["full"] for k in ("NH3","MMfull")])
    grid = rotate(o)
    v = star["grid"]-C*np.log(SITE)
    m = abs(v)<95.
    now = star["flux"]+star["all"]
    def join(f):
        return np.interp(star["grid"],grid,f)
    scale = np.median(now[m]/join(o.observe(o.flux,o.p))[m])
    o.p[4] = np.log(scale)
    np.testing.assert_allclose(join(o.observe(o.flux,o.p))[m],now[m],atol=2.e-7)
    d = family()
    d = d[d.family&d.u.isin(UPPER)].copy()
    h = pd.read_csv(E/"ammonia_hitran.csv")
    d = d.merge(h[["u","l","wav","A_hitran"]],on=["u","l"],validate="1:1")
    assert len(d)==6
    assert abs(d.nu-d.wav).max()<.0005
    def tau(df,width=1.):
        return p.nh3*1.e-6*absorption(o,"NH3",df,width)
    new = tau(d)
    past = d.assign(nu=d.old,el=d.old_el)
    old = tau(past)
    start = o.response(old-new)
    flux = now+join(start)
    np.testing.assert_allclose(flux[m],(star["flux"]+star["other"])[m],atol=2.e-6)
    # The rest of the NH3 branch is current in both spectra.
    out = dict(grid=star["grid"],flux=flux,updated=-join(start))
    out.update({k:y for k,y in star.items() if k.startswith("water") or k in ("nh3","methane")})
    def response(k,z):
        out[k] = join(o.response(z-new)-start)
    response("omit",0.)
    for k,a in [("half",.5),("weak",.9),("strong",1.1),("double",2.)]:
        response(k,old*a)
        response("current_"+k,new*a)
    for k,a in [("narrow",.7),("wide",1.3)]:
        response(k,tau(past,a))
        response("current_"+k,tau(d,a))
    response("hitran",tau(d.assign(nu=d.wav,A=d.A_hitran)))
    for a in (-.5,.25,.5,.75,1.25,1.5,2.):
        response(f"step{int(100*a)}",tau(past.assign(nu=d.old+a*(d.nu-d.old),
                                                     el=d.old_el+a*(d.el-d.old_el))))
    pair = d.u.isin(UPPER[:2])
    for k,q in [("pair",pair),("others",~pair)]+[(str(uid),d.u==uid) for uid in UPPER]:
        response("move_"+k,tau(pd.concat([d[q],past[~q]])))
    # Include the W2024 shifts of measured water levels on either side.
    w = o.lines[abs(C*np.log(1.e4/o.lines.nu/SITE))<150.]
    shifts = updates(0.)
    water = {k:shifts[k] for k in set(w.u)|set(w.l) if k in shifts}
    du,dl = w.u.map(water).fillna(0.),w.l.map(water).fillna(0.)
    change = o.absorption(w.assign(nu=w.nu+du-dl,el=w.el+dl))-o.absorption(w)
    response("w24",old+change)
    response("current_w24",new+change)
    # Stress test with independent errors for the strongest nearby blends.
    # A shift direction spans the stated uncertainty up to 0.5 cm^-1.
    blends = []
    for tag,ppm in [("CH4",p.ch4),("NH3",p.nh3)]:
        z = pd.read_csv(E/f"trace{tag}_81_lines.csv")
        other = z[(z.target==SITE)&~z.u.isin(UPPER)].nlargest(8,"s")
        for j in range(len(other)):
            line = other.iloc[[j]]
            delta = min(.5,max(.01,line.unc.iloc[0]))
            def single(dx):
                return 1.e-6*ppm*absorption(o,tag,line.assign(nu=line.nu+dx))
            ref = single(0.)
            key = f"blend_{tag}_{j}"
            out[key+"_strength"] = join(o.response(ref*.2))
            for sign in (-1,1):
                # Divide by sqrt(2) for two independent signed alternatives.
                out[key+str(sign)] = join(o.response(single(sign*delta)-ref))/np.sqrt(2.)
            blends.append(dict(component=c,species=tag,upper=line.u.iloc[0],lower=line.l.iloc[0],
                               wavenumber=line.nu.iloc[0],offset=delta,peak=abs(out[key+"_strength"][m]).max()))
    assert np.isfinite(list(out.values())).all()
    np.testing.assert_allclose(out["current_w24"][m]-out["updated"][m],
                               join(o.response(change))[m],atol=1.e-9)
    np.savez_compressed(f"{name}_{c}.npz",**out)
    print(c,len(out),len(water),len(blends),np.max(abs(out["updated"])),flush=True)
    return blends


if __name__=="__main__":
    name = sys.argv[1]
    pd.DataFrame([x for c in "AB" for x in build(name,c)]).to_csv(name+"_blends.csv",index=False)
