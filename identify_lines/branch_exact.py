"""Recompute transferred changes before emission and extend to higher J."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from catalog import BASE,C,states,water
from disk import integrate,rings
from exojax.rt.emis import ArtEmisPure
from opacity import xs

E = Path("mceg/evidence")
SITES = {79:[(79,227904)],81:[(81,276786),(82,289279)],83:[(83,326770),(83,339379)]}


def targets(m):
    d = pd.read_csv(E/"strength_days.csv").query("fold=='order'")
    coef = d.groupby(["target","model"])[["weak","width"]].median().unstack()
    width = 1.+.2*coef.width.width
    intensity = 1.-.1*coef.weak.line
    if m==76:
        a = pd.read_csv(E/"strength_controls.csv")
        index = np.array([abs(width.index-t).argmin() for t in a.site])
        np.testing.assert_allclose(width.index[index],a.site,rtol=0.,atol=1.e-8)
        return a.assign(width=width.values[index],strength=intensity.values[index])
    # Predict the additional lines at the same factors as the 137511 test.
    orders = dict((u,n) for n,u in SITES[m])
    a = pd.concat([water(b,1.e-24) for b in ({79:[44],81:[45],83:[46]}[m])])
    q = states()["labels"]
    u,l = q[a.u],q[a.l]
    a = a[a.u.isin(orders)&(l[:,4]==2)&(l[:,5]==l[:,3]-1)&
          np.all(u-l==[0,0,1,1,2,-1],axis=1)].copy()
    assert len(a)==len(orders)
    return a.assign(site=1.e4/a.nu,order=a.u.map(orders),
                    width=width.at[2.34201],strength=intensity.at[2.34201])


def compute(m,c,a):
    ref = {76:"slabMM",79:"grad79MM",81:"gradNH",83:"grad83"}[m]
    depth = "slabMM" if m==76 else f"depth{m}"
    z = np.load(f"data/{depth}_{c}_layers.npz")
    old = np.load(f"data/{ref}_{c}.npz")
    x,t,p,q = [z[k] for k in ("grid","temp","pressure","vmr")]
    art = ArtEmisPure(.001,50.,len(t),nu_grid=x,nstream=24)
    kernel = rings(art.mus,art.weights,.75,z["spin"])
    def emit(dx):
        tau = z["opacity"]+dx
        assert tau.min()>-1.e-10
        return integrate(np.asarray(art.run_intensity(tau.clip(0.),t)),kernel)[::-1]
    f = emit(0.)
    norm = np.quantile(f,.8)
    out = dict(flux=f/norm,grid=C*np.log(1.e4/x[::-1]))
    np.testing.assert_allclose(out["flux"],old["flux"]+(old["all"] if m==81 else 0.),atol=1.e-9)
    if m==76:
        h = np.load(f"data/condHot_{c}.npz")
        out.update({k:v for k,v in h.items() if k.startswith("blend_") or k in ["no_ch4","HITEMP"]})
    else:
        out["no_ch4"] = (emit(-z["ch4"])-f)/norm
        out["blend_ch4"] = .5*out["no_ch4"]
        out["blend_h2o"] = .5*old["water_w24" if m==81 else "w24"]
    def opacity(frame,factor=1.):
        return q[0]*z["units"]*xs(x,frame,BASE,t,p*factor)
    base = opacity(a)
    assert (z["opacity"]-base).min()>-1.e-9
    edits = dict(weaken=opacity(a.assign(A=a.A*a.strength))-base,
                 strengthen=opacity(a.assign(A=a.A*(2.-a.strength)))-base,omit=-base)
    for name,sign in [("narrow",1.),("wide",-1.)]:
        edits[name] = sum(opacity(part,1.+sign*(factor-1.)) for factor,part in a.groupby("width"))-base
    if m==83:
        d = water(46,1.e-26)
        local = d[abs(C*np.log(1.e4/d.nu/2.14736)+12.)<10.]
        three = local[local.u.isin([395461,519671,320534])]
        assert len(three)==3
        edits.update(triple=opacity(three),local=opacity(local),no_local=-opacity(local))
    for name,delta in edits.items():
        out[name] = (emit(delta)-f)/norm
    return out


if __name__=="__main__":
    name,m = sys.argv[1],int(sys.argv[2])
    d = targets(m)
    d.to_csv(name+"_lines.csv",index=False,float_format="%.12g")
    for c in "AB":
        z = compute(m,c,d)
        np.savez_compressed(name+"_"+c+".npz",**z)
        print(c,len(d),*(f"{k}={np.max(abs(z[k])):.5f}" for k in ["weaken","narrow","omit"]))
