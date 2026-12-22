"""Test a common water width correction learned outside all selected lines."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from catalog import BASE,C
from disk import integrate,rings
from exojax.rt.emis import ArtEmisPure
from opacity import water_lines,xs

E = Path("mceg/evidence")


def widths():
    d = pd.read_csv(E/"bt2_width.csv").query("clean and not selected")
    jl,_,ju,_ = d.key.str.split("_",expand=True).astype(int).values.T
    d = d.assign(jl=jl,ju=ju).query("10<=jl<=13 and ju==jl+1")
    # Give each control transition equal weight over the available temperatures.
    cols = ["jl","u","l"]
    factors = d.groupby(cols).factor.median().groupby("jl").agg(["median","size"])
    assert (factors["size"]>=5).all()
    a = pd.read_csv(E/"strength_controls.csv")[["u","l","order","site"]]
    b = pd.read_csv(E/"branch_open.csv").query("order<79").rename(columns={"target":"site"})
    sites = pd.concat([a,b[a.columns]]).drop_duplicates(["u","l"])
    return factors,sites


def build(c,name,factors,sites):
    z = dict(np.load(f"data/slabMM_{c}_layers.npz"))
    ref = np.load(f"data/condHot_{c}.npz")
    x,t,p,q = (z[k] for k in ("grid","temp","pressure","vmr"))
    art = ArtEmisPure(.001,50.,len(t),nu_grid=x,nstream=24)
    kernel = rings(art.mus,art.weights,.75,z["spin"])
    def emit(delta):
        tau = z["opacity"]+delta
        assert tau.min()>-1.e-9
        return integrate(np.asarray(art.run_intensity(tau.clip(0.),t)),kernel)[::-1]
    f = emit(0.)
    scale = np.quantile(f,.8)
    out = {k:v for k,v in ref.items() if k.startswith("blend_") or k in ["grid","flux","mix","no_ch4","HITEMP"]}
    np.testing.assert_allclose(f/scale,out["flux"],atol=1.e-10)
    a = water_lines(x)
    d = a.query("10<=jl<=13 and ju==jl+1").copy()
    d["factor"] = d.jl.map(factors["median"])
    d["controls"] = d.jl.map(factors["size"])
    targets = d.merge(sites,validate="1:1")
    assert len(targets)==len(sites)
    if c=="A":
        targets.to_csv(name+"_lines.csv",index=False,float_format="%.12g")
    def depth(lines,factor=1.):
        return q[0]*z["units"]*xs(x,lines,BASE,t,p*factor)
    def change(lines):
        return sum(depth(b,k) for k,b in lines.groupby("factor"))-depth(lines)
    fixed = change(targets)
    coupled = change(d)
    wings = pd.read_csv(E/"wing_lines.csv").query("u==137511").iloc[0]
    intensity = (wings.A_ucl/wings.A-1.)*depth(targets.query("u==137511"))
    edits = dict(selected=fixed,branch=coupled,others=coupled-fixed,
                 common=depth(a,factors["median"].median())-depth(a),
                 ucl=intensity,both=coupled+intensity,
                 lower=-.08*depth(targets),extra=coupled-.08*depth(targets))
    for k,delta in edits.items():
        out[k] = (emit(delta)-f)/scale
    core = abs(out["grid"]-C*np.log(2.34201))<=6.
    print(c,len(d),len(a),{k:round(out[k][core].mean(),6) for k in edits})
    np.savez_compressed(f"{name}_{c}.npz",**out)


if __name__=="__main__":
    factors,sites = widths()
    print(factors)
    for c in "AB":
        build(c,sys.argv[1],factors,sites)
