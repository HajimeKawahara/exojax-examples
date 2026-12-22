"""Separate the 4821.48 cm-1 displacement from the four-line sulfide blend."""

import sys

import numpy as np
import pandas as pd

from catalog import BASE,water
from disk import integrate,rings
from exojax.rt.emis import ArtEmisPure
from k_sulfide import groups
from opacity import xs

DU = -.14
SITE = 2.07405


def build(c):
    z = np.load(f"data/depth86_{c}_layers.npz")
    ref = np.load(f"data/grad86_{c}.npz")
    check = np.load(f"data/sBound86_{c}.npz")
    x,t,p,q = [z[k] for k in ("grid","temp","pressure","vmr")]
    art = ArtEmisPure(.001,50.,len(t),nu_grid=x,nstream=24)
    ring = rings(art.mus,art.weights,.75,z["spin"])
    def emit(delta):
        tau = z["opacity"]+delta
        assert tau.min()>-1.e-8
        return integrate(np.asarray(art.run_intensity(tau.clip(0.),t)),ring)[::-1]
    base = emit(0.)
    scale = np.quantile(base,.8)
    np.testing.assert_allclose(base/scale,ref["flux"],atol=1.e-9)
    out = dict(grid=ref["grid"],flux=ref["flux"])
    for k in ("w24","no_ch4","no_nh3","no_co2","no_h218o"):
        out["blend_"+k] = .5*ref[k]
    full,drop,lines,balance = groups(86,x,t,p,z["units"],q[0],q[6])
    def response(delta):
        return (emit(delta)-base)/scale
    np.testing.assert_allclose(response(-full),ref["no_h2s"],atol=1.e-9)
    np.testing.assert_allclose(response(drop),check["native_drop"]-check["revert"],atol=1.e-9)
    a = water(48,1.e-26).query("u==276896 and l==295303")
    assert len(a)==1
    old = lines[1]
    def line(du,k=1.):
        b = a.assign(nu=a.nu+du-a.dl,el=a.el+a.dl)
        return q[0]*z["units"]*xs(x,b,BASE,t,p*k)
    np.testing.assert_allclose(old,q[0]*z["units"]*xs(x,a,BASE,t,p),atol=1.e-10)
    shifted = line(DU)
    # The common six-line perturbation was fitted to model responses only.
    # Carry the second line's intensity change along with its shift.
    d = pd.read_csv("mceg/evidence/sulfide_common.csv").query(
        "order==86 and sample=='rr' and cut==.85 and choice=='bound10'").d1.item()
    variants = dict(old=0.,lower=line(0.)-old,omit=-old,move=shifted-old,
                    reverse=line(-DU)-old,half=.5*shifted-old,twice=2.*shifted-old,
                    sharp=line(DU,.7)-old,broad=line(DU,1.3)-old,
                    balance=balance,balanced_move=balance+(1.+d)*(shifted-old))
    for name,tau in variants.items():
        for suffix,step in [("",0.),("_drop",drop)]:
            if name!="old" or suffix:
                out[name+suffix] = response(tau+step)
    for ppm in (25,35,45,60):
        factor = ppm*1.e-6/q[6]
        add = (factor-1.)*full
        for name,tau in [("base",add),("move",add+shifted-old)]:
            out[f"{name}{ppm}"] = response(tau)
            out[f"{name}{ppm}_drop"] = response(tau+factor*drop)
    print(c,abs(out["move"]).max(),abs(out["old_drop"]).max(),flush=True)
    return out


def score(d,key,t,names):
    from rr_science import test
    if t!=SITE:
        return pd.DataFrame(),[]
    sample,rows = test(d,key,t,names)
    keep = ("old_drop","move","move_drop","omit","balance_drop")
    return sample.drop(columns=[k for k in names if k not in keep]),[r for r in rows if r.get("scale")==1.]


if __name__=="__main__":
    name,*args = sys.argv[1:]
    if not args:
        for c in "AB":
            np.savez_compressed(f"{name}_{c}.npz",**build(c))
    elif name.startswith("eso"):
        from eso_science import run
        run(name,args[0],[61],[60000,0],False,score)
    else:
        from rr_heads import run
        labels = [k for k in np.load(f"data/{args[0]}_A.npz") if k!="grid" and not k.startswith("blend_")]
        run(name,args[0],86,labels,args[1:],score)
