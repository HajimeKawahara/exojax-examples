"""Test the two linked K lines against changes in methane, CO and line profiles."""

import sys

import numpy as np
import pandas as pd

from catalog import BASE,C,states,water
from disk import integrate,rings
from exojax.rt.emis import ArtEmisPure
from exojax.utils.information import orthramp_gaussian,orthramp_compare
from opacity import xs
from r22_links import FAMILY,delta

SITES = (2.32248,2.303749)
TESTS = ["linked","remove","network","lab","low_ch4","low_and_linked"]
CO = ["width","pressure","column","co_weak","co_sharp"]
OTHER = ["weaken","sharpen","spin","blur"]
METHANE = ["switch","no_ch4"]
NAMES = TESTS+CO+OTHER+METHANE


def build(c,name):
    bank = dict(np.load(f"data/condFree_{c}.npz"))
    extra = np.load(f"data/condBranch_{c}.npz")
    np.testing.assert_array_equal(bank["flux"],extra["flux"])
    bank.update({k:extra[k] for k in NAMES if k not in bank and k in extra})
    z = dict(np.load(f"data/slabMM_{c}_layers.npz"))
    x,t,p = z["grid"],z["temp"],z["pressure"]
    art = ArtEmisPure(.001,50.,len(t),nu_grid=x,nstream=24)
    kernel = rings(art.mus,art.weights,.75,z["spin"])
    def emit(change):
        tau = z["opacity"]+change
        assert tau.min()>=-1.e-8
        return integrate(np.asarray(art.run_intensity(tau.clip(0.),t)),kernel)[::-1]
    base = emit(0.)
    scale = np.quantile(base,.8)
    np.testing.assert_allclose(base/scale,bank["flux"],atol=1.e-10)
    a = water(43,1.e-26)
    main = a[(a.u==426250)&(a.l==395348)|(a.u==444245)&(a.l==426221)]
    assert len(main)==2
    levels = [*FAMILY,*main.l]
    d = a[a.u.isin(levels)|a.l.isin(levels)]
    state = states()
    w = {i:state["w24"][i]-state["pok"][i] for i in levels}
    offset = delta()
    def depth(d):
        return z["vmr"][0]*z["units"]*xs(x,d,BASE,t,p)
    old = depth(d)
    for k,f in [("network",0.),("linked",1.)]:
        shifts = {i:v+f*offset*(i in FAMILY) for i,v in w.items()}
        du,dl = (d[key].map(shifts).fillna(0.) for key in ("u","l"))
        step = depth(d.assign(nu=d.nu+du-dl,el=d.el+dl))-old
        bank[k] = (emit(step)-base)/scale
    bank["remove"] = (emit(-depth(main))-base)/scale
    for k,v in [("low_ch4",0.),("low_and_linked",step)]:
        bank[k] = (emit(v-.25*z["ch4"])-base)/scale
    for k in NAMES:
        assert np.isfinite(bank[k]).all()
    keep = {k:v for k,v in bank.items() if k in NAMES+["grid","flux"] or k.startswith("blend_")}
    np.savez_compressed(f"{name}_{c}.npz",**keep)


def compare(d,key,site,names):
    if site not in SITES:
        return pd.DataFrame(),[]
    v = d["x"]-C*np.log(site)
    use = d["good"]&(abs(v)<50.)&(d["tr"]>=.85)
    if use.sum()<16:
        return pd.DataFrame(),[]
    n = use.sum()
    size = max(64,1<<(int(n)-1).bit_length())
    white = d["white"](use)
    def pad(a):
        return np.pad(white(a),[(0,size-n),(0,0)][:a.ndim])
    y = d["pred"]
    g = d["response"]
    base = np.column_stack([y,y*v/50.,d["shift"]])
    modes = np.column_stack([g[k] for k in NAMES])
    a = orthramp_gaussian(pad(d["resid"]),pad(base),pad(modes),np.ones(size),
                          gaussian_modes=pad(d["control"]))
    r,h = a["normal_residual"],a["normal_responses"]
    others = CO+OTHER+METHANE
    scenarios = dict(fixed=[],CO=CO,methane=METHANE,shape=OTHER,free=others,
                     free_mix=others+["lab"],intensity=others+["remove"])
    results = orthramp_compare(r,h,h[:,:len(TESTS)],np.ones(len(r)),
                               parameter_names=NAMES,scenarios=scenarios)
    core = use&(abs(v)<6.)
    shift = d["tr"]*d["contrast"]
    def avg(value):
        return np.mean(value[core]/shift[core]) if core.any() else np.nan
    meta = dict(**key,target=site,pixels=n,core=core.sum(),obs=avg(d["resid"]))
    signals = pd.DataFrame([dict(**meta,**{k:avg(g[k]) for k in TESTS})])
    rows = []
    for label,z in results.items():
        for j,k in enumerate(TESTS):
            if k in scenarios[label]:
                continue
            q,b = float(z["q"][j]),float(z["score"][j])
            raw = float(a["q"][j])
            rows.append(dict(**meta,case=label,proposal=k,q=q,gain=2*b-q,
                             retained=q/raw if raw>1.e-15 else np.nan))
    return signals,rows


if __name__=="__main__":
    name,*args = sys.argv[1:]
    if not args:
        for c in "AB":
            build(c,name)
    elif args[1]=="eso":
        from eso_science import run
        run(name,args[0],[31],[60000,0],True,compare)
    else:
        from rr_heads import run
        run(name,args[0],77,["flux"]+NAMES,args[1:],compare)
