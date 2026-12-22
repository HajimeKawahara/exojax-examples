"""Exchange H2S widths on matched lines at fixed opacity of other species."""

import sys

import numpy as np
import pandas as pd
from scipy.special import voigt_profile

from catalog import partition,strengths
from exojax.database.core.broadening import doppler_sigma,gamma_exomol,gamma_hitran,gamma_natural


SITES = {86:[2.07405],90:[1.98139],92:[1.94519],110:[1.62739,1.62640],118:[1.51877]}
SEVEN = [35560,34135,21497,18237,22589,26244,17190]


def responses(o,record,parts,controls=True,cell=False):
    a = pd.read_csv("mceg/evidence/sulfide_links.csv")
    a = a[a.target.isin(SITES[o.m])&a.hit.notna()].copy()
    assert not a.duplicated(["u","l"]).any() and len(a)
    base = "data/1H2-32S__AYT2"
    pf = partition(base)
    levels = pd.read_csv(base+".states.bz2",sep=r"\s+",header=None,index_col=0,usecols=[0,1,2])
    u,l = a.u.values,a.l.values
    el,g = levels.loc[l,1].values,levels.loc[u,2].values
    np.testing.assert_allclose(levels.loc[u,1].values-el,a.nu.values,rtol=0.,atol=1.e-7)
    src = np.load("data/ayt"+("K" if o.m<90 else "")+".npz")
    coef = pd.DataFrame(dict(src)).set_index(["u","l"]).loc[list(zip(u,l)),"A"].values
    t = o.bg["temp"][:,None]
    p = o.bg["pressure"][:,None]
    gamma = gamma_exomol(p,t,.5,.07)
    h2 = gamma_hitran(.85*p,t,0.,a.nh.values,a.gh.values,0.)
    he = gamma_hitran(.15*p,t,0.,a["ne"].values,a["ge"].values,0.)
    def depth(nu,coeff,width,mask):
        nu,coeff = nu[mask],coeff[mask]
        sigma = np.asarray(doppler_sigma(nu,t,33.98772))
        line = np.array([strengths(T,coeff,g[mask],nu,el[mask],pf) for T in t[:,0]])
        gamma_l = (np.broadcast_to(width,(len(p),len(a)))[:,mask]+gamma_natural(coeff))
        dist = o.grid[:,None]-nu
        xs = np.array([voigt_profile(dist,s,h)@b for s,h,b in zip(sigma,gamma_l,line)])
        return xs*o.units*(1.e-6*record["h2s"])
    nu = a.nu.values
    np.testing.assert_allclose(strengths(1300.,coef,g,nu,el,pf),a.S,rtol=1.e-8,atol=0.)
    masks = {"matched":np.ones(len(a),bool)}
    if o.m==90:
        masks["seven"] = np.isin(u,SEVEN)
        assert sum(masks["seven"])==7
    if o.m==110:
        masks.update(blue=np.isin(u,[30132,28822]),red=np.isin(u,[25057,12276]))
    # Keep the MODIT grid and widths unchanged when computing the
    # complementary opacity. Put the selected lines back by direct Voigt
    # summation in both predictions, including the unmodified reference.
    from exojax.database.exomol.api import MdbExomol
    from exojax.opacity.modit.api import OpaModit
    step = np.log(o.grid[1]/o.grid[0])
    n = int(12./(o.grid[1]-o.grid[0]))
    grid = o.grid[0]*np.exp(np.arange(-n,len(o.grid)+n+len(o.grid)%2)*step)
    db = MdbExomol("H2S/1H2-32S/AYT2",nurange=grid[[0,-1]],local_databases=".",
                   broadf=False,broadf_download=False,engine="pytables")
    opa = OpaModit(db,grid,Tarr_list=t[:,0],Parr=p[:,0])
    log_s = np.asarray(db.logsij0)
    def remainder(subset):
        remove = np.isin(np.rint(db.nu_lines*1.e6),np.rint(nu[subset]*1.e6))
        assert remove.sum()==subset.sum()
        opa.mdb.logsij0 = np.where(remove,-np.inf,log_s)
        xs = np.asarray(opa.xsmatrix(t[:,0],p[:,0]))[:,n:n+len(o.grid)]
        return np.maximum(xs,0.)*o.units*(1.e-6*record["h2s"])
    np.testing.assert_allclose(remainder(np.zeros(len(a),bool)),parts[0],atol=1.e-12)
    out = {}
    if controls:
        from source_library import local
        out = local(o,record,parts)
    if cell:
        from blends import methane
        from volatiles import hitran
        assert o.m==110
        ch = methane()
        center = 1.e4/1.62739
        hot = ch[(abs(ch.wav-center)<1.3)&(ch.El>=1800.)]
        delta = np.zeros_like(parts[1])
        for side,d in hot.groupby(np.where(hot.wav>center,"blue","red")):
            tau = record["ch4"]*hitran(o,16.,d)
            out["cell_"+side] = o.response(-np.minimum(parts[1],tau))
            delta += tau
        # Clamp interpolation errors between two MODIT grids.
        record["cell_clip"] = np.max(abs(o.response(-np.minimum(parts[1],delta))
                                         -o.response(-delta)))
        delta = -np.minimum(parts[1],delta)
        out["cell"] = o.response(delta)
        out["half_cell"] = o.response(.5*delta)
    for name,mask in masks.items():
        old = depth(nu,coef,gamma,mask)
        revised = depth(nu,coef,h2+he,mask)
        alternate = depth(a.hit.values,coef*a.A_ratio.values,h2+he,mask)
        rest = remainder(mask)
        ref = o.response(rest+old-parts[0])
        out["no_"+name] = o.response(rest-parts[0])-ref
        out["width_"+name] = o.response(rest+revised-parts[0])-ref
        out["alt_"+name] = o.response(rest+alternate-parts[0])-ref
        if cell:
            # Conditional omission, including the joint radiative transfer.
            without = o.response(delta+rest-parts[0])
            with_group = o.response(delta+rest+old-parts[0])
            out["cell_no_"+name] = out["cell"]+without-with_group
        err = abs(ref).max()
        print(name,len(nu[mask]),err,flush=True)
        record["mesh_"+name] = err
        if name=="matched":
            out["narrow25"] = o.response(25./record["h2s"]*(rest+revised)-parts[0])-ref
    return out


def gradient_test(o,vmr,full,opacity,emit):
    """Repeat the order 90 test with the fixed gradient atmosphere."""
    base = emit(opacity)
    o.m = 90
    o.response = lambda delta: (emit(opacity+delta)-base)/np.quantile(base,.8)
    out = responses(o,{"h2s":vmr*1.e6},[full],False)
    return {k:v*np.quantile(base,.8) for k,v in out.items()}


if __name__=="__main__":
    from source_library import make
    name,m,ch4,*flags = sys.argv[1:]
    cell = flags==["--cell"]
    assert not flags or (cell and ch4=="HITEMP")
    make(name,int(m),ch4,"NHfull",lambda *a:responses(*a,cell=cell))
