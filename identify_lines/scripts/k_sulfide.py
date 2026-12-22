"""Recover intrinsic spectra for transferring H2S tests to different rotations."""

import sys

import numpy as np
import pandas as pd

from disk import integrate,rings
from exojax.database.exomol.api import MdbExomol
from exojax.opacity.modit.api import OpaModit
from exojax.rt.emis import ArtEmisPure
from opacity import BASE,xs
from sulfide_common import E
from sulfide_profiles import SEVEN,SITES


def groups(m,x,t,p,units,water,sulfur):
    site, = SITES[m]
    a = pd.read_csv(E/"sulfide_links.csv")
    g = a[(a.target==site)&a.hit.notna()]
    g = g[abs(g.vel)<12.] if m==86 else g[g.u.isin(SEVEN)]
    n = int(12./(x[1]-x[0]))
    grid = x[0]*np.exp(np.arange(-n,len(x)+n+len(x)%2)*np.log(x[1]/x[0]))
    db = MdbExomol("H2S/1H2-32S/AYT2",nurange=grid[[0,-1]],local_databases=".",
                   broadf=False,broadf_download=False,engine="pytables")
    take = np.isin(np.rint(db.nu_lines*1.e6),np.rint(g.nu.values*1.e6))
    assert take.sum()==len(g)==(4 if m==86 else 7)
    opa = OpaModit(db,grid,Tarr_list=t,Parr=p)
    def depth():
        s = np.asarray(opa.xsmatrix(t,p))[:,n:n+len(x)]
        return sulfur*units*np.maximum(s,0.)
    full = depth()
    opa.mdb.logsij0 = np.where(take,-np.inf,np.asarray(db.logsij0))
    drop = depth()-full
    w = pd.read_csv(E/"sulfide_water.csv").query("order==@m").sort_values("slot")
    coef = pd.read_csv(E/"sulfide_common.csv").query(
        "order==@m and cut==.85 and sample=='rr' and choice=='bound10'")
    d = coef[[f"d{j}" for j in range(6)]].values[0]
    changes = np.stack([water*units*xs(x,w.loc[[i]],BASE,t,p) for i in w.index])
    change = np.einsum("i,ijk->jk",d,changes)
    return full,drop,changes,change


def source(c,m):
    label = "depth86" if m==86 else "btDepth90"
    z = dict(np.load(f"data/{label}_{c}_layers.npz"))
    ref = np.load(f"data/sBound{m}_{c}.npz")
    x,t,p,q = [z[k] for k in ("grid","temp","pressure","vmr")]
    art = ArtEmisPure(.001,50.,len(t),nu_grid=x,nstream=24)
    k = rings(art.mus,art.weights,.75,z["spin"])
    def render(change):
        tau = z["opacity"]+change
        assert tau.min()>-1.e-8
        intensity = np.asarray(art.run_intensity(tau.clip(0.),t))
        return np.stack([(2*art.mus*art.weights)@intensity,integrate(intensity,k)])[:,::-1]
    base = render(0.)
    norm = np.quantile(base,.8,axis=1)[:,None]
    np.testing.assert_allclose(base[1]/norm[1],ref["flux"]+ref["revert"],atol=1.e-9)
    def delta(tau,check=None):
        value = (render(tau)-base)/norm
        if check:
            np.testing.assert_allclose(value[1],ref[check]-ref["revert"],atol=1.e-8)
        return value[0]
    full,drop,changes,change = groups(m,x,t,p,z["units"],q[0],q[6])
    return dict(grid=ref["grid"],flux=base[0]/norm[0],drop=delta(drop,"native_drop"),
                balance=delta(drop+change,"native_bound10"),
                water_only=delta(change,"native_with_bound10"),no_h2s=delta(-full),
                blend_ch4=delta(-.5*z["ch4"]),blend_water=delta(.1*changes.sum(0)))


if __name__=="__main__":
    name,m = sys.argv[1:]
    for c in "AB":
        out = source(c,int(m))
        np.savez_compressed(f"{name}_{c}.npz",**out)
        print(c,max(abs(out["drop"])),max(abs(out["balance"])),flush=True)
