"""Check the shared water branch in the 48-layer CO band model."""

import sys

import numpy as np
import pandas as pd

from catalog import BASE, C, CO, carbon_monoxide, states, water
from co_extent import depths
from disk import integrate, rings
from exojax.rt.emis import ArtEmisPure
from opacity import xs


def lines(head):
    sites = pd.read_csv("mceg/evidence/branch_open.csv")
    factors = pd.read_csv("mceg/evidence/exact76_lines.csv")
    f = factors.groupby("order")[["width","strength"]].median()
    # Use the same transfer to order 79 as the higher-J controls.
    f.loc[79] = f.loc[76]
    a = pd.concat([water(b,1.e-26) for b in ((42,43) if head else (44,))],ignore_index=True)
    q = states()["labels"]
    u,l = q[a.u],q[a.l]
    d = a[np.all(u-l==[0,0,1,1,2,-1],axis=1)&np.all(l[:,:3]==0,axis=1)].copy()
    sites = sites[(sites.order<79)==head]
    v = C*np.log(1.e4/d.nu.values[:,None]/sites.target.values)
    idx = abs(v).argmin(axis=1)
    d["distance"] = abs(v).min(axis=1)
    d["order"] = sites.order.to_numpy()[idx]
    d["peak"] = pd.MultiIndex.from_frame(d[["u","l"]]).isin(pd.MultiIndex.from_frame(sites[["u","l"]]))
    assert d.peak.sum()==(5 if head else 2)
    return d[d.distance<80.].join(f,on="order")


def library(a,head,c):
    prefix,source = ("slabMM","condReach") if head else ("depth79","grad79MM")
    z = dict(np.load(f"data/{prefix}_{c}_layers.npz"))
    ref = dict(np.load(f"data/{source}_{c}.npz"))
    x,t,p,q = [z[k] for k in ("grid","temp","pressure","vmr")]
    art = ArtEmisPure(.001,50.,len(t),nu_grid=x,nstream=24)
    kernel = rings(art.mus,art.weights,.75,z["spin"])
    def emit(dx):
        tau = z["opacity"]+dx
        assert tau.min()>=-1.e-9
        return integrate(np.asarray(art.run_intensity(tau.clip(0.),t)),kernel)[::-1]
    flux = emit(0.)
    scale = np.quantile(flux,.8)
    np.testing.assert_allclose(flux/scale,ref["flux"],atol=1.e-10)
    def depth(d,width=1.):
        return q[0]*z["units"]*xs(x,d,BASE,t,p*width)
    out = {k:value for k,value in ref.items() if k.startswith("blend_") or
           k in ["grid","flux","mix","lab","narrow","wide","pressure","no_ch4","w24"]}
    if head:
        delta,audit = depths(z)
        assert audit.radius.max()<1.
        co = delta["lab"]
        np.testing.assert_allclose((emit(co)-flux)/scale,out["lab"],atol=1.e-9)
    else:
        out.update(blend_h2o=.5*ref["w24"],blend_ch4=.5*ref["no_ch4"])
    edits = {}
    for part,k in [(a[a.peak],""),(a,"all_")]:
        base = depth(part)
        edits[k+"weaken"] = depth(part.assign(A=part.A*part.strength))-base
        edits[k+"sharpen"] = sum(depth(d,f) for f,d in part.groupby("width"))-base
        if not k:
            edits.update(reverse=-edits["weaken"],omit=-base,
                         broaden=sum(depth(d,2.-f) for f,d in part.groupby("width"))-base)
    if head:
        edits.update(mixed_weak=co+edits["weaken"],mixed_sharp=co+edits["sharpen"])
        d = carbon_monoxide()
        e,v = np.loadtxt(CO+".states.bz2",usecols=[1,4],unpack=True)
        u,l = d.u-1,d.l-1
        d = d.assign(nu=e[u]-e[l],vu=v[u],vl=v[l])
        # The nearest 3-1 R lines are almost coincident with water.
        d = d.query("vu==3 and vl==1 and ju==jl+1 and jl in [42,50]")
        assert len(d)==2
        def carbon(width):
            return q[1]*z["units"]*xs(x,d,CO,t,p*width)
        base = carbon(1.)
        edits.update(co_weak=-.1*base,co_sharp=carbon(.8)-base)
    for k,dx in edits.items():
        out[k] = (emit(dx)-flux)/scale
    assert all(np.isfinite(v).all() for v in out.values())
    print(c,len(a),list(out),flush=True)
    return out


if __name__=="__main__":
    name,band = sys.argv[1:]
    head = band=="CO"
    a = lines(head)
    a.to_csv(name+"_lines.csv",float_format="%.12g",index=False)
    for c in "AB":
        np.savez_compressed(f"{name}_{c}.npz",**library(a,head,c))
