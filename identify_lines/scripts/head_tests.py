"""Conditional CO mixing, CH4 abundance and off-site NH3 tests on one disk."""

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ammonia_transfer import UPPER,delta,family
from co_mixing import ArtEmisPure,C,changes,integrate,rings


def build(prefix,component,alternate=None,hydrogen=False):
    parent = dict(np.load(f"data/{prefix}_{component}.npz"))
    z = dict(np.load(f"data/{prefix}_{component}_layers.npz"))
    x,t,p,spin,q,units = (z[k] for k in ("grid","temp","pressure","spin","vmr","units"))
    grid = C*np.log(1.e4/x[::-1])
    np.testing.assert_allclose(parent["grid"],grid)
    art = ArtEmisPure(.001,50.,len(t),nu_grid=x,nstream=24)
    np.testing.assert_allclose(art.pressure,p)
    kernel = rings(art.mus,art.weights,.75,spin)
    def emit(dx):
        tau = z["opacity"]+dx
        assert tau.min()>=-1.e-9
        return integrate(np.asarray(art.run_intensity(tau.clip(0.),t)),kernel)[::-1]
    ref = emit(0.)
    scale = np.quantile(ref,.8)
    np.testing.assert_allclose(ref/scale,parent["flux"],atol=1.e-10)
    diff,audit = changes(x,t,p,units*q[1],hydrogen=hydrogen)
    assert {r["vlower"] for r in audit}=={0,1,2}
    for d in diff.values():
        assert (z["co"]+d).min()>=-1.e-10
    mix = diff["mix"]
    diff.update(half_ch4=-.5*z["ch4"],mix_half=mix-.5*z["ch4"],mix_none=mix-z["ch4"])
    if alternate:
        alt = dict(np.load(f"data/{alternate}_{component}_layers.npz"))
        np.testing.assert_array_equal(x,alt["grid"])
        switch = alt["ch4"]-z["ch4"]
        np.testing.assert_allclose(z["opacity"]+switch,alt["opacity"],atol=1.e-9)
        diff.update(switch=switch,mix_switch=mix+switch)
        if hydrogen:
            diff.update(h2_switch=diff["h2"]+switch,h2_flat_switch=diff["h2_flat"]+switch,
                        h2_raw_switch=diff["h2_raw"]+switch)
    # These secondary lines were not used to choose a branch position.
    # Test returning them to their earlier positions against a current baseline.
    d = family()
    d = d[d.u.isin(UPPER)&d.nu.between(x[0],x[-1])&~d.family].copy()
    proxy = SimpleNamespace(grid=x,bg=dict(temp=t.clip(max=2000.),pressure=p,h2=.85),units=units)
    for label,mask in [("old_pair",d.u.isin(UPPER[:2])),("old_other",~d.u.isin(UPPER[:2]))]:
        assert mask.sum()>0
        diff[label] = delta(proxy,d[mask],q[4]*1.e6)
    out = {k:parent[k] for k in ["grid","flux","no_ch4","no_minor","no_nh3","w24"]}
    for name,dx in diff.items():
        out[name] = (emit(dx)-ref)/scale
        assert np.isfinite(out[name]).all()
    # Use the same uncertainty basis for all competing changes, including
    # a local CO width perturbation corresponding to 10 percent.
    out.update(blend_width=.2*(out["wide"]-out["narrow"]),blend_methane=.5*out["no_ch4"],
               blend_minor=.3*out["no_minor"],blend_water=.5*out["w24"],
               blend_nh3=.5*out["no_nh3"],blend_h2s=.5*parent["no_h2s"])
    return out,pd.DataFrame(audit).assign(component=component),d


if __name__=="__main__":
    name,prefix,*alt = [s for s in sys.argv[1:] if s!="--hydrogen"]
    tables = []
    for c in "AB":
        out,report,lines = build(prefix,c,*alt,hydrogen="--hydrogen" in sys.argv)
        np.savez_compressed(name+"_"+c+".npz",**out)
        tables.append(report)
        print(c,report.ratio.max(),flush=True)
    pd.concat(tables).to_csv(name+"_audit.csv",index=False,float_format="%.10g")
    lines.to_csv(name+"_secondary.csv",index=False,float_format="%.12g")
