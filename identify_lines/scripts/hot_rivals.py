"""Compare the individual water and methane blends on the same opacity grid."""

from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import sys

import numpy as np
import pandas as pd

from disk import integrate, rings
from exojax.rt.emis import ArtEmisPure
from hot_blend import BASE, TARGET, groups, variants, xs
from trace_opacity import absorption

E = Path("mceg/evidence")


def edits(o,water,ch4,nh3):
    x,t,p = o.grid,o.bg["temp"],o.bg["pressure"]
    def depth(d):
        return water*o.units*xs(x,d,BASE,t,p)
    a,_ = groups()
    change = variants(a,depth)
    # Same methane group as the local fit. Split the components by position.
    d = pd.read_csv(E/"traceCH4_83_lines.csv")
    d = d[(d.unc<=.01)&(d.s>5.e-24)&(abs(d.v)<20.)]
    assert len(d)==8
    for label,lines in d.groupby(np.select([d.v<-12.,d.v<0.],["ch_blue","ch_red"],"ch_core")):
        change[label] = .5*ch4*absorption(o,"CH4",lines)
    change["eight"] = sum(change[k] for k in ("ch_blue","ch_red","ch_core"))
    b = pd.read_csv(E/"traceNH3_83_lines.csv").query("u==3204371")
    assert len(b)==1
    o.bg["temp"] = t.clip(max=2000.)
    change["highj"] = .5*nh3*absorption(o,"NH3",b)
    o.bg["temp"] = t
    return change


def disk(c):
    z = np.load(f"data/depth83_{c}_layers.npz")
    ref = np.load(f"data/grad83_{c}.npz")
    x,t,p,q = [z[k] for k in ("grid","temp","pressure","vmr")]
    o = SimpleNamespace(grid=x,units=z["units"],bg=dict(temp=t,pressure=p,h2=.85))
    art = ArtEmisPure(.001,50.,len(t),nu_grid=x,nstream=24)
    kernel = rings(art.mus,art.weights,.75,z["spin"])
    def emit(dx):
        tau = z["opacity"]+dx
        assert tau.min()>-1.e-8
        return integrate(np.asarray(art.run_intensity(tau.clip(0.),t)),kernel)[::-1]
    f = emit(0.)
    norm = np.quantile(f,.8)
    np.testing.assert_allclose(f/norm,ref["flux"],atol=1.e-9)
    out = {k:ref[k] for k in ("grid","flux","no_ch4","no_h2s","no_nh3")}
    out.update({k:(emit(dx)-f)/norm for k,dx in edits(o,q[0],q[5],q[4]).items()})
    out.update(blend_ch4=.5*ref["no_ch4"],blend_h2o=.5*ref["w24"])
    np.testing.assert_allclose(out["three"],np.load(f"data/exact83_{c}.npz")["triple"],atol=1.e-9)
    return out


def dwarf(name):
    from t6_blends import Column,background,calibrate,compare,depth,full,source,train
    z = background(83,"A",1050.)
    o = Column(z)
    o.m = 83
    z["ch4"],z["current"] = full(o,"CH4"),full(o,"NH3")
    h2s = 25.*depth(o,None)
    z["cia"] += h2s
    model = source(o)
    centers = pd.read_csv("table4.csv").rest_um.values
    fits,scores = [],[]
    with ZipFile("data/tannock.zip") as archive:
        file, = [f for f in archive.namelist() if f.endswith("order_083.txt")]
        data = np.loadtxt(archive.open(file),delimiter=",",unpack=True)
        for t in (1000,1100):
            b = np.loadtxt(archive.open(f"Bobcat_Alternate_A_Model_teff{t}logg5.txt"))[::-1].T
            obs = calibrate(data,b,centers)
            r,_ = train(o,t,b,centers,"current",model)
            fits.append(dict(**r,scatter=obs[5]["scatter"]))
            p = np.log(z["pressure"])
            temp = np.interp(p,np.linspace(p[0],p[-1],7),[r[f"T{i}"] for i in range(7)])
            tau = (z["cia"]+1.e-6*r["water"]*z["h2o"]+3.e-4*z["co"]
                   +r["methane"]*z["ch4"]+r["ammonia"]*z["current"])
            base = np.asarray(o.art.run(tau,temp))
            d = edits(o,*[r[k]*1.e-6 for k in ("water","methane","ammonia")])
            d["no_h2s"] = -h2s
            for key,dx in d.items():
                assert (tau+dx).min()>-1.e-8
                change = np.asarray(o.art.run((tau+dx).clip(0.),temp))/base-1.
                test,_ = compare(o,TARGET,data,obs,change)
                scores.append(dict(teff=t,proposal=key,**test))
    pd.DataFrame(fits).to_csv(name+"_fits.csv",index=False)
    pd.DataFrame(scores).to_csv(name+"_scores.csv",index=False)


if __name__=="__main__":
    name = sys.argv[1]
    if "--dwarf" in sys.argv:
        dwarf(name)
    else:
        for c in "AB":
            np.savez_compressed(f"{name}_{c}.npz",**disk(c))
