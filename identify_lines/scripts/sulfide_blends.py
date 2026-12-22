"""Recheck sulfide groups with water pressure and intensity uncertainty."""

from copy import copy
import sys

import numpy as np
import pandas as pd

from catalog import BASE,C,water
from disk import integrate,rings
from exojax.database.exomol.api import MdbExomol
from exojax.opacity.lpf.api import OpaDirect
from exojax.opacity.modit.api import OpaModit
from exojax.rt.emis import ArtEmisPure
from opacity import xs
from sulfide_profiles import SEVEN,SITES

E = "mceg/evidence/"


def lines(m):
    site, = SITES[m]
    a = water(int(100/site),1.e-26)
    a = a[abs(C*np.log(1.e4/a.nu/site))<50.].copy()
    d = pd.read_csv(E+"bt2_blends.csv").query("clean and not selected")
    d[["jl","ju"]] = d.key.str.split("_",expand=True)[[0,2]].astype(int)
    z = d.groupby(["jl","ju","u","l"]).factor.median()
    factors = z.groupby(["jl","ju"]).agg(["median","size"])
    a = a.join(factors,on=["jl","ju"])
    a["factor"] = a["median"].where(a["size"]>=3,1.)
    a["mode"] = a.S.rank(method="first",ascending=False)<=6
    group = pd.read_csv(E+"sulfide_links.csv")
    group = group[(group.target==site)&group.hit.notna()]
    if m==90:
        group = group[group.u.isin(SEVEN)]
        assert len(group)==7
    if m==86:
        group = group[abs(group.vel)<12.]
        assert len(group)==4
    assert len(group)>0
    return a,group


def compute(m,c,lines,group,bounded=False):
    layer = "depth86" if m==86 else f"btDepth{m}"
    z = dict(np.load(f"data/{layer}_{c}_layers.npz"))
    ref = np.load(f"data/grad{m}_{c}.npz")
    x,t,p,q = [z[k] for k in ("grid","temp","pressure","vmr")]
    art = ArtEmisPure(.001,50.,len(t),nu_grid=x,nstream=24)
    kernel = rings(art.mus,art.weights,.75,z["spin"])
    def emit(delta):
        tau = z["opacity"]+delta
        assert tau.min()>-1.e-8
        return integrate(np.asarray(art.run_intensity(tau.clip(0.),t)),kernel)[::-1]
    old = emit(0.)
    norm = np.quantile(old,.8)
    np.testing.assert_allclose(old/norm,ref["flux"],atol=1.e-9)
    def steam(a,k):
        return q[0]*z["units"]*xs(x,a,BASE,t,p*k)
    changed = sum(steam(b,k)-steam(b,1.) for k,b in lines.groupby("factor") if k!=1.)
    base = emit(changed)
    def response(delta):
        return (emit(changed+delta)-base)/norm
    out = dict(grid=ref["grid"],flux=base/norm,revert=(old-base)/norm)
    strong = lines[lines["mode"]].sort_values("S")
    if not bounded:
        for i,(idx,line) in enumerate(strong.iterrows()):
            out[f"blend_strength{i}"] = response(.1*steam(lines.loc[[idx]],line.factor))
    for k in ("w24","no_ch4","no_nh3","no_co2","no_h218o"):
        out["blend_"+k] = .5*ref[k]
    # Omit the group on exactly the same MODIT mesh, without subtracting
    # a direct line profile from an interpolated one in a nearly empty layer.
    n = int(12./(x[1]-x[0]))
    grid = x[0]*np.exp(np.arange(-n,len(x)+n+len(x)%2)*np.log(x[1]/x[0]))
    db = MdbExomol("H2S/1H2-32S/AYT2",nurange=grid[[0,-1]],
                   local_databases=".",broadf=False,broadf_download=False,engine="pytables")
    take = np.isin(np.rint(db.nu_lines*1.e6),np.rint(group.nu.values*1.e6))
    assert take.sum()==len(group)
    lines_db = copy(db)
    lines_db.apply_mask_mdb(take)
    direct = q[6]*z["units"]*np.asarray(OpaDirect(lines_db,x).xsmatrix(t,p))
    opa = OpaModit(db,grid,Tarr_list=t,Parr=p)
    def mesh():
        a = np.asarray(opa.xsmatrix(t,p))[:,n:n+len(x)]
        return q[6]*z["units"]*np.maximum(a,0.)
    full = mesh()
    np.testing.assert_allclose((emit(-full)-old)/norm,ref["no_h2s"],atol=1.e-9)
    opa.mdb.logsij0 = np.where(take,-np.inf,np.asarray(db.logsij0))
    rest = mesh()
    selected = full-rest
    err = max(abs(response(rest+direct-full)))
    assert err<.001
    if bounded:
        # These fixed coefficients were selected from model responses alone.
        cut = .65 if m==92 else .85
        table = pd.read_csv(E+"sulfide_common.csv").query(
            "order==@m and cut==@cut and sample=='rr'").set_index("choice")
        ids = pd.read_csv(E+"sulfide_water.csv").query("order==@m").sort_values("slot")
        np.testing.assert_array_equal(ids[["u","l"]],strong[["u","l"]])
        out["drop"] = response(-selected)
        out["native_drop"] = response(-changed-selected)
        for variant,delta in [("grid",0.),("native",-changed)]:
            tau = np.array([steam(lines.loc[[i]],r.factor if variant=="grid" else 1.)
                            for i,r in strong.iterrows()])
            for k in ["bound3","bound10","bound30","BT2","UCL"]:
                coef = table.loc[k,[f"d{i}" for i in range(6)]].to_numpy(float)
                perturbed = delta+np.einsum("i,ijk->jk",coef,tau)
                out[f"{variant}_{k}"] = response(perturbed-selected)
                out[f"{variant}_with_{k}"] = response(perturbed)
        print(c,err,abs(out["drop"]).max(),abs(out["grid_bound10"]).max())
        return out
    out.update(drop=response(-selected),rest=response(direct-full),zero=response(-full))
    for ppm in [25,35,45,60]:
        scale = ppm*1.e-6/q[6]
        out[f"ppm{ppm}"] = response((scale-1.)*full)
        out[f"drop{ppm}"] = response((scale-1.)*full-scale*selected)
    print(c,len(group),err,abs(out["revert"]).max(),abs(out["drop"]).max())
    return out


if __name__=="__main__":
    name,m = sys.argv[1],int(sys.argv[2])
    a,group = lines(m)
    bounded = sys.argv[3:]==["--bounded"]
    if not bounded:
        a.to_csv(name+"_lines.csv",index=False,float_format="%.11g")
    for c in "AB":
        np.savez_compressed(f"{name}_{c}.npz",**compute(m,c,a,group,bounded))
