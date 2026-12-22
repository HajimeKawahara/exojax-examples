"""Check the order 76 doublets on the two 48-layer reference columns."""

import sys

import numpy as np
import pandas as pd

from blue_side import BASE,C,CO,E,water
from disk import integrate,rings
from exojax.rt.emis import ArtEmisPure
from opacity import xs


def build(c):
    z = np.load(f"data/slabMM_{c}_layers.npz")
    ht = np.load(f"data/slabCO_{c}_layers.npz")
    parent = np.load(f"data/condHot_{c}.npz")
    x,t,p,q = [z[k] for k in ("grid","temp","pressure","vmr")]
    art = ArtEmisPure(.001,50.,len(t),nu_grid=x,nstream=24)
    kernel = rings(art.mus,art.weights,.75,z["spin"])
    def emit(change):
        tau = z["opacity"]+change
        assert tau.min()>-1.e-10
        return integrate(np.asarray(art.run_intensity(tau.clip(0.),t)),kernel)[::-1]
    ref = emit(0.)
    norm = np.quantile(ref,.8)
    out = {k:v for k,v in parent.items() if k.startswith("blend_") or k in
           ["grid","flux","no_ch4","HITEMP","no_precise","no_missed","no_seen"]}
    np.testing.assert_allclose(C*np.log(1.e4/x[::-1]),out["grid"])
    np.testing.assert_allclose(ref/norm,out["flux"],atol=1.e-10)
    switch = ht["opacity"]-z["opacity"]
    np.testing.assert_allclose(switch,ht["ch4"]-z["ch4"],atol=1.e-10)
    np.testing.assert_allclose((emit(switch)-ref)/norm,out["HITEMP"],atol=1.e-9)
    def opacity(d,base=BASE):
        return q[int(base==CO)]*z["units"]*xs(x,d,base,t,p)
    a = pd.read_csv(E/"blue_water.csv").query("ju>=20")
    old,new = opacity(a),opacity(a.assign(nu=a.w24,el=a.el+a.dl))
    co = pd.read_csv(E/"blue_co.csv")
    e = np.loadtxt(CO+".states.bz2",usecols=1)
    hot = opacity(co.assign(nu=e[co.u-1]-e[co.l-1]),CO)
    assert (z["co"]-hot).min()>-1.e-9
    d = water(42,1.e-26)
    low = d[d.u.isin([203761,137511])&d.l.isin([175222,112185])]
    assert len(low)==2
    strong = opacity(low)
    # The two strongest low-energy lines lie in separate Table 4 windows.
    edits = dict(pairs=new-old,reverse=opacity(a.assign(nu=2*a.nu-a.w24))-old,
                 omit=-old,strong=1.25*new-old,weak=.75*new-old,low_center=-.1*strong,
                 high_center=.1*strong,no_r=-hot,more_r=9*hot,ht_pairs=switch+new-old,
                 ht_strong=switch+1.25*new-old,ht_omit=switch-old)
    for k,delta in edits.items():
        out[k] = (emit(delta)-ref)/norm
    for k in edits:
        print(c,k,np.abs(out[k]).max(),flush=True)
    np.savez_compressed(f"{sys.argv[1]}_{c}.npz",**out)


if __name__=="__main__":
    for c in "AB":
        build(c)
