"""Test the high-J water line in the blue wing of the CO 3–1 head."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from catalog import BASE,C,water
from opacity import xs

SITE = 2.32248
E = Path("mceg/evidence")


def line():
    d = water(43,1.e-26).query("u==426250 and l==395348")
    assert len(d)==1
    return d


def positions():
    # Independent empirical alternatives, without assigning either peak.
    data = Path("data/S0022285206000646-mmc1.txt").read_text().splitlines()
    peaks = [float(r.split("(")[0]) for r in data if r.strip().startswith("4306.")]
    assert peaks[:2]==[4306.07002,4306.14729]
    bt = pd.read_csv("data/bt203500.dat").query("u==426250 and l==395348")
    return dict(torch=peaks[0],second=peaks[1],bt2=bt.bt2_nu.item())


def edits(depth):
    a = line()
    z = depth(a)
    moved = {k:depth(a.assign(nu=x)) for k,x in positions().items()}
    w24 = depth(a.assign(nu=a.nu+a.du-a.dl,el=a.el+a.dl))
    return dict(drop=-z,half=-.5*z,network=w24-z,insert=moved["torch"],
                **{k:v-z for k,v in moved.items()})


def disk(name,c):
    from disk import integrate,rings
    from exojax.rt.emis import ArtEmisPure
    z = dict(np.load(f"data/slabMM_{c}_layers.npz"))
    ref = np.load(f"data/condBranch_{c}.npz")
    x,t,p,q = [z[k] for k in ("grid","temp","pressure","vmr")]
    art = ArtEmisPure(.001,50.,len(t),nu_grid=x,nstream=24)
    kernel = rings(art.mus,art.weights,.75,z["spin"])
    def emit(change):
        tau = z["opacity"]+change
        assert tau.min()>-1.e-8
        return integrate(np.asarray(art.run_intensity(tau.clip(0.),t)),kernel)[::-1]
    base = emit(0.)
    norm = np.quantile(base,.8)
    np.testing.assert_allclose(base/norm,ref["flux"],atol=1.e-10)
    out = {k:ref[k] for k in ref if k.startswith("blend_") or k in
           ("grid","flux","mix","lab","weaken","co_weak","co_sharp","no_ch4")}
    def depth(a):
        return q[0]*z["units"]*xs(x,a,BASE,t,p)
    for k,v in edits(depth).items():
        out[k] = (emit(v)-base)/norm
    core = abs(out["grid"]-C*np.log(SITE))<=6.
    print(c,{k:round(float(v[core].mean()),6) for k,v in out.items() if k not in ("grid","flux")})
    np.savez_compressed(f"{name}_{c}.npz",**out)


def narrow(name,t,p,scan=None):
    from stellar import GRID,VMR,compare,cross_sections,parameters,sky,sky_offset,spectra
    old,co,_ = cross_sections(SITE,line(),t,p,background=scan!="raw",variants={})
    x = 1.e4/SITE*np.exp(-GRID[::-1]/C)
    def depth(a):
        return 1.e22*xs(x,a,BASE,np.array([t]),np.array([p]))[0,::-1]
    variants = edits(depth)
    variants["proposal"] = variants.pop("torch")
    if scan:
        a = line()
        old = old+variants["drop"]
        grid = np.unique(np.r_[np.arange(430575,430636)/100.,list(positions().values()),
                                a.nu,a.nu+a.du-a.dl])
        variants = {f"{v:.7f}":depth(a.assign(nu=v)) for v in grid}
        variants["proposal"] = variants.pop(f'{positions()["torch"]:.7f}')
    models = old,co,{k:old+v for k,v in variants.items()}
    stars = pd.read_csv(E/"kDwarfs.csv").query(
        "water_contrast>4 and abs(odd-water)<=2 and abs(even-water)<=2")
    params = [parameters(k,np.load("data/hitran/standard_atmosphere.npz")) for k in VMR]
    centers = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target])
    out,earth = ([],[],[]),{}
    for star in stars.itertuples():
        for s in spectra(Path("data")/star.filename):
            if s[1][0]<C*np.log(SITE)+star.rv<s[1][-1]:
                k = sky_offset(star.filename,star.rv)
                if k not in earth:
                    earth[k] = sky(SITE,params,k)
                compare(star,s,SITE,models,earth[k],centers,out,k)
    for tag,d in zip(("fits","scores","samples"),(pd.DataFrame(out[0]),pd.DataFrame(out[1]),pd.concat(out[2]))):
        d.to_csv(f"{name}_{tag}.csv",index=False,float_format="%.10g")


if __name__=="__main__":
    name,*args = sys.argv[1:]
    if args:
        narrow(name,*map(float,args[:2]),*args[2:])
    else:
        for c in "AB":
            disk(name,c)
