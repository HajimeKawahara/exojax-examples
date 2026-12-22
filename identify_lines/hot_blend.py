"""Resolve possible contributors at 4657 cm^-1 including weak hot water."""

import sys

import numpy as np
import pandas as pd

from catalog import BASE, C, water
from opacity import xs

TARGET = 2.14736


def groups():
    d = water(46)
    d["v"] = C*np.log(1.e4/d.nu/TARGET)
    core = d[abs(d.v+12.)<10.]
    known = core[core.S>=1.e-26]
    assert len(known)==52
    return known,d[d.S<1.e-26]


def variants(a,depth):
    def line(ids):
        d = a[a.u.isin(ids)]
        assert len(d)==len(ids)
        return d
    third = line([320534])
    pair = line([519671,502771])
    blue = line([395461])
    known = line([519671,395461])
    both = depth(pair)
    high = depth(third)
    three = high+depth(known)
    # Align the unmeasured upper level with the stronger torch peak only
    # as a sensitivity test. The peak has a separate measured assignment.
    lab = pd.read_csv("mceg/evidence/torch46_peaks.csv")
    peak, = lab.loc[(lab.labels==1)&(lab.height>.004),"nu"].unique()
    aligned = depth(third.assign(nu=peak))
    reverse = depth(third.assign(nu=2.*third.nu-peak))
    network = depth(known.assign(nu=known.nu+known.du-known.dl,el=known.el+known.dl))-depth(known)
    return dict(pair=both,proposal=high,blue=depth(blue),three=three,remove=-three,
                no_third=-high,no_pair=-both,lab=aligned-high,mirror=reverse-high,
                lab_more=2.*aligned-high,w24_pair=network,red=both+high,
                hot=.5*depth(a[a.el>9000.]),warm=.5*depth(a[a.el<=9000.]))


def narrow(temp,p):
    from stellar import GRID,cross_sections
    a,weak = groups()
    x = 1.e4/TARGET*np.exp(-GRID[::-1]/C)
    def depth(d):
        return 1.e22*xs(x,d,BASE,np.array([temp]),np.array([p]))[0,::-1]
    old,co,_ = cross_sections(TARGET,a,temp,p,variants={})
    extra = depth(weak[weak.nu.between(x[0]-2.,x[-1]+2.)])
    ref = old+extra
    return ref,co,dict(cut=old,**{k:ref+v for k,v in variants(a,depth).items()})


def disk(c):
    from disk import integrate,rings
    from exojax.rt.emis import ArtEmisPure
    a,weak = groups()
    z = np.load(f"data/depth83_{c}_layers.npz")
    ref = np.load(f"data/exact83_{c}.npz")
    x,t,p,q = [z[k] for k in ("grid","temp","pressure","vmr")]
    art = ArtEmisPure(.001,50.,len(t),nu_grid=x,nstream=24)
    kernel = rings(art.mus,art.weights,.75,z["spin"])
    def depth(d):
        return q[0]*z["units"]*xs(x,d,BASE,t,p)
    def emit(tau):
        assert tau.min()>-1.e-8
        return integrate(np.asarray(art.run_intensity(tau.clip(0.),t)),kernel)[::-1]
    opacity = z["opacity"]
    f = emit(opacity)
    norm = np.quantile(f,.8)
    np.testing.assert_allclose(f/norm,ref["flux"],atol=1.e-9)
    edits = variants(a,depth)
    np.testing.assert_allclose((emit(opacity+edits["three"])-f)/norm,ref["triple"],atol=1.e-9)
    # Keep every weak transition whose bounded wings touch this grid.
    full = opacity+depth(weak[weak.nu.between(x[0]-2.,x[-1]+2.)])
    base = emit(full)
    out = dict(grid=ref["grid"],flux=base/norm,cut=(f-base)/norm)
    edits["no_ch4"] = -z["ch4"]
    for label,dx in edits.items():
        out[label] = (emit(full+dx)-base)/norm
    out["blend_ch4"] = .5*out["no_ch4"]
    out["blend_h2o"] = ref["blend_h2o"]
    return out


if __name__=="__main__":
    name,*params = sys.argv[1:]
    if params:
        from branch_narrow import run
        run(name,*map(float,params),cluster_bank=narrow)
    else:
        for c in "AB":
            np.savez_compressed(f"{name}_{c}.npz",**disk(c))
