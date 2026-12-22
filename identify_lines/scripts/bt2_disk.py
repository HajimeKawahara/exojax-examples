"""Test water widths from other BT2 intervals before changing a blended carrier."""

from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd

from bt2_rotation import E,standard
from catalog import BASE
from disk import integrate,rings
from exojax.rt.emis import ArtEmisPure
from opacity import water_lines,xs


def ammonia(z,t,p,q):
    from ammonia_transfer import UPPER,family
    from trace_opacity import absorption
    a = family().merge(pd.read_csv(E/"lab_lines.csv")[["u","l","direct","ratio"]],
                       on=["u","l"],validate="1:1")
    b = a[a.u.isin(UPPER[:2])]
    assert len(b)==2
    o = SimpleNamespace(grid=z["grid"],bg=dict(temp=t.clip(max=2000.),pressure=p,h2=.85),
                        units=z["units"])
    def depth(d):
        return q[4]*absorption(o,"NH3",d)
    current = depth(b)
    old = depth(b.assign(nu=b.old,el=b.old_el))
    return dict(pair_old=old-current,pair_drop=-current,
                pair_lab=depth(b.assign(nu=b.direct,A=b.A*b.ratio))-current)


def build(name,m,c,layer,sites):
    z = dict(np.load(f"data/{layer}_{c}_layers.npz"))
    ref = np.load(f"data/tan{m}_{c}.npz")
    x,t,p,q = [z[k] for k in ("grid","temp","pressure","vmr")]
    art = ArtEmisPure(.001,50.,len(t),nu_grid=x,nstream=24)
    ring = rings(art.mus,art.weights,.75,z["spin"])
    def emit(delta):
        total = z["opacity"]+delta
        assert total.min()>-1.e-8
        return integrate(np.asarray(art.run_intensity(total.clip(0.),t)),ring)[::-1]
    base = emit(0.)
    scale = np.quantile(base,.8)
    out = {k:v for k,v in ref.items() if k in ("grid","flux") or k.startswith("blend_")}
    np.testing.assert_allclose(base/scale,ref["flux"],atol=1.e-9)
    def flux(delta):
        return (emit(delta)-base)/scale
    a = water_lines(x)
    distances = abs(a.nu.values[:,None]-1.e4/sites)
    a["site"] = sites[distances.argmin(1)]
    a = a[distances.min(1)<2.5].copy()
    table = pd.read_csv(E/"bt2_rotation.csv")
    def depth(d,factor=1.):
        return q[0]*z["units"]*xs(x,d,BASE,t,p*factor)
    def factor(d,method):
        site,j,u = d.iloc[0][["site","jl","ju"]]
        w = table[(table.site==site)&(table.jl==j)&(table.method==method)].sort_values("T")
        if len(w)<2:
            return np.ones_like(t)
        temp = w["T"].values
        ratio = w["median"].values/standard(int(j),int(u),temp)
        return np.interp(np.log(t),np.log(temp),ratio)
    groups = a.groupby(["site","jl","ju"])
    native = depth(a)
    shifts = {}
    for label in ("far","band","opposite"):
        def adjust(d):
            f = factor(d,"far" if label=="opposite" else label)
            return depth(d,2.-f if label=="opposite" else f)
        shifts[label] = sum(adjust(d) for _,d in groups)-native
        out[label] = flux(shifts[label])
    far = shifts["far"]
    if m in [77,86]:
        if m==77:
            from r22 import positions
            b = a.query("u==426250 and l==395348")
            moved = b.assign(nu=positions()["torch"])
        else:
            b = a.query("u==276896 and l==295303")
            moved = b.assign(nu=b.nu-.14-b.dl,el=b.el+b.dl)
        assert len(b)==1
        f = factor(b,"far")
        shift = depth(moved,f)-depth(b,f)
        out["move"] = flux(depth(moved)-depth(b))
        out["far_move"] = flux(far+shift)
    if m==81:
        for key,diff in ammonia(z,t,p,q).items():
            out[key] = flux(diff)
            out["far_"+key] = flux(far+diff)
    if m in [86,90,92]:
        from sulfide_pressure import opacity
        gas = opacity(m,x,t,p,q[6]*z["units"])
        for k in ("mixture","drop","weak","inside"):
            delta = gas[k]-gas["native"]
            np.testing.assert_allclose(flux(delta),ref[k],atol=1.e-9)
            out[k] = flux(far+delta)
            if m==86:
                out[k+"_move"] = flux(far+shift+delta)
        out["none"] = flux(far-gas["native"])
    print(m,c,len(a),len(groups),max(abs(out["far"])),max(abs(out["band"]-out["far"])),flush=True)
    np.savez_compressed(f"{name}_{c}.npz",**out)


if __name__=="__main__":
    name,m,layer,*sites = sys.argv[1:]
    for c in "AB":
        build(name,int(m),c,layer,np.array(sites,float))
