"""Apply the H2 and He prescriptions to every retained AYT2 line in a slab."""

import sys

import numpy as np
import pandas as pd

from check_atlas import C
from disk import integrate,rings
from exojax.database.core.broadening import gamma_hitran,gamma_natural
from exojax.database.exomol.api import MdbExomol
from exojax.opacity.modit.api import OpaModit
from exojax.opacity.modit.modit import exomol,xsmatrix_zeroscan
from exojax.rt.emis import ArtEmisPure
from sulfide_law import levels,widths
from sulfide_profiles import SEVEN,SITES

E = "mceg/evidence/"


def opacity(m,x,t,p,units):
    n = int(12./(x[1]-x[0]))
    grid = x[0]*np.exp(np.arange(-n,len(x)+n+len(x)%2)*np.log(x[1]/x[0]))
    db = MdbExomol("H2S/1H2-32S/AYT2",nurange=grid[[0,-1]],local_databases=".",
                   broadf=False,broadf_download=False,engine="pytables")
    lines = pd.DataFrame(dict(np.load("data/ayt"+("K" if m<90 else "")+".npz")))
    lines = lines[lines.nu.between(*grid[[0,-1]])]
    state = levels()
    states = state.loc[lines.l]
    # Coincident ortho/para doublets can have identical A, energy and J.
    def key(nu,e,j,a,g):
        return pd.MultiIndex.from_arrays([np.rint(1.e6*nu),np.rint(1.e6*e),j,a,g])
    idx = key(lines.nu,states[1],states[3],lines.A,state.loc[lines.u,2])
    ka = pd.Series(states[7].values,index=idx,copy=False)
    assert ka.index.is_unique
    j = np.asarray(db.jlower)
    k = ka.loc[key(db.nu_lines,db.elower,j,db.A,db.gpp)].to_numpy()
    assert np.all((k>=0)&(k<=j))
    opa = OpaModit(db,grid,Tarr_list=t,Parr=p)
    def crop(a):
        return units*np.maximum(0.,np.asarray(a)[:,n:n+len(x)])
    full = crop(opa.xsmatrix(t,p))
    c,i,r,w = opa.opainfo
    s,orig,doppler = exomol(db,t,p,r,db.molmass)
    def mesh(gamma,skip=False,bins=48):
        g = np.asarray(gamma)
        nodes = np.geomspace(.999*g.min(1),1.001*g.max(1),bins).T
        y = xsmatrix_zeroscan(c,i,r,w,doppler,gamma,np.where(skip,0.,s),grid,nodes)
        return crop(y)
    h2,he = widths(j,k)
    def mix(h):
        return r/db.nu_lines*(gamma_natural(db.A)
            +gamma_hitran(.85*p[:,None],t[:,None],0.,.70,h,0.)
            +gamma_hitran(.15*p[:,None],t[:,None],0.,.46,he,0.))
    gamma = mix(h2)
    tau = mesh(gamma)
    out = dict(native=full,remesh=mesh(orig),mixture=tau,fine=mesh(gamma,bins=80),
               low_j=mesh(mix(np.where(j<2,np.where(j==0,.0191,np.where(k==0,.5055,.2213)),h2))))
    if m in SITES:
        site, = SITES[m]
        a = pd.read_csv(E+"sulfide_links.csv")
        group = a[(a.target==site)&a.hit.notna()]
        if m==86:
            group = group[abs(group.vel)<12.]
        if m==90:
            group = group[group.u.isin(SEVEN)]
        take = np.isin(np.rint(1.e6*db.nu_lines),np.rint(1.e6*group.nu.values))
        assert take.sum()==len(group)>0
        out["drop"] = mesh(gamma,take)
        out["inside"] = mesh(gamma,abs(C*np.log(1.e4/db.nu_lines/site))<25.)
        out["outside"] = mesh(gamma,abs(C*np.log(1.e4/db.nu_lines/site))>=25.)
        out["weak"] = mesh(gamma,~take)
        print("Group",len(group),len(j),flush=True)
    return out


def build(c,m,layer,name):
    z = np.load(f"data/{layer}_{c}_layers.npz")
    ref = np.load(f"data/{name}_{c}.npz")
    x,t,p,q = [z[k] for k in ("grid","temp","pressure","vmr")]
    art = ArtEmisPure(.001,50.,len(t),nu_grid=x,nstream=24)
    ring = rings(art.mus,art.weights,.75,z["spin"])
    tau = opacity(m,x,t,p,q[6]*z["units"])
    original = tau.pop("native")
    def emit(s):
        total = z["opacity"]-original+s
        assert total.min()>-1.e-8
        return integrate(np.asarray(art.run_intensity(total.clip(0.),t)),ring)[::-1]
    f = emit(original)
    scale = np.quantile(f,.8)
    np.testing.assert_allclose(f/scale,ref["flux"]+(ref["all"] if m==81 else 0.),atol=1.e-9)
    out = dict(grid=ref["grid"],flux=f/scale,omit=(emit(0.)-f)/scale)
    if m!=81:
        np.testing.assert_allclose(out["omit"],ref["no_h2s"],atol=1.e-9)
    for k in ("w24","no_ch4","no_nh3","no_co2","no_h218o","water_w24","methane","nh3"):
        if k in ref:
            out["blend_"+k] = .5*ref[k]
    for ppm in (25,35,45,60):
        tau[f"ppm{ppm}"] = tau["mixture"]*ppm*1.e-6/q[6]
    for k,s in tau.items():
        out[k] = (emit(s)-f)/scale
    print(c,q[6]*1.e6,max(abs(out["omit"])),max(abs(out["remesh"])),
          max(abs(out["fine"]-out["mixture"])),max(abs(out["mixture"])),flush=True)
    return out


if __name__=="__main__":
    name,m,layer,ref = sys.argv[1:]
    for c in "AB":
        np.savez_compressed(f"{name}_{c}.npz",**build(c,int(m),layer,ref))
