"""Measure shift responses at each transition, including edge and null tests."""

import sys

import numpy as np
import pandas as pd

from crowding import local_modes
from exojax.utils.information import orthramp_gaussian
from joint import sky_modes
from model import Order
from profiles import velocity
from telluric import VMR, column_templates, parameters

SHIFTS = np.arange(-15,16)*.04


def responses(o,r):
    # Share the lower-state correction equally. Propagate the upper change
    # to every modeled transition in the order.
    lower = {r.l:r.dl}
    old = o.level_response(lower)
    g = np.stack([o.level_response(lower|{r.u:k})-old for k in SHIFTS],axis=1)
    np.testing.assert_allclose(g[:,15],0.,atol=1.e-10)
    line = o.lines[(o.lines.u==r.u)&(o.lines.l==r.l)]
    assert len(line)==1
    other = o.lines[((o.lines.u==r.l)|(o.lines.l==r.l))&~o.lines.index.isin(line.index)]
    edit = np.zeros_like(o.tau)
    if len(other):
        du,dl = [(other[k]==r.l)*r.dl for k in ("u","l")]
        edit = o.absorption(other.assign(nu=other.nu+du-dl,el=other.el+dl))-o.absorption(other)
    drop = o.response(edit-o.absorption(line))-old
    return old,np.column_stack([g,drop])


def fit(o,r,sky):
    v = velocity(o.wave,r.wave,o.rv)
    inside = o.good&(abs(v)<=65.)
    if inside.sum()<12:
        return
    trans,earth = sky_modes(o,r.wave,*sky)
    previous,g = responses(o,r)
    local,_ = local_modes(o,(r.wave,r.u,r.l))
    modes = np.column_stack([earth,local])
    for cut in (0.,.85):
        use = inside&(trans>=cut)
        if use.sum()<12:
            continue
        white = o.whiten(use)
        def design(a):
            x = white(a)
            return np.pad(x,[(0,96-len(x)),(0,0)][:x.ndim])
        nuisance = design(modes)
        nuisance = np.pad(nuisance,[(0,0),(0,64-nuisance.shape[1])])
        h = design(g)
        for model,base in [("atlas",o.ref),("column",o.direct)]:
            null = base+previous
            fixed = design(np.column_stack([null,null*v/65,np.gradient(null,v)]))
            residual = o.y-null
            score = orthramp_gaussian(design(residual),fixed,h,np.ones(96),gaussian_modes=nuisance)
            core = use&(abs(v)<=10.)
            row = dict(order=r.order,component=o.component,target=r.target,kind=r.kind,u=r.u,l=r.l,
                       site=r.wave,primary=r.search,listed=r.table4,preferred=r.preferred,
                       cut=cut,model=model,n=use.sum(),core=core.sum(),
                       mean=residual[core].mean() if core.any() else np.nan)
            for i,k in enumerate(np.r_[SHIFTS,np.nan]):
                yield dict(**row,delta=k,omit=i==len(SHIFTS),q=float(score["q"][i]),
                           gain=float(2*score["score"][i]-score["q"][i]),
                           central=g[core,i].mean() if core.any() else np.nan)


def build(c,m,sites):
    try:
        return Order(c,m,sites)
    except ValueError as exc:
        if "maximum number of function evaluations" not in str(exc):
            raise
    # Retry only an exhausted evaluation budget without changing the
    # published pilot implementation, controls, objective or convergence test.
    from unittest.mock import patch
    from scipy.optimize import least_squares
    def longer(*args,**kwargs):
        return least_squares(*args,**(kwargs|dict(max_nfev=240)))
    print("Retry fit",c,m,flush=True)
    with patch("model.least_squares",longer):
        return Order(c,m,sites)


def run(name,orders):
    d = pd.read_csv("mceg/evidence/unlinked_lines.csv")
    gas = [parameters(k,np.load("data/hitran/standard_atmosphere.npz")) for k in VMR]
    bvc = np.load("data/native.npz")["bvc"]
    rows = []
    for m in orders:
        sites = d[d.order==m]
        stars = [build(c,m,sites.wave.to_numpy()) for c in "AB"]
        for r in sites.itertuples():
            sky = (*column_templates(r.wave,gas),bvc)
            for o in stars:
                rows.extend(fit(o,r,sky))
        print(m,len(sites),len(rows),flush=True)
    pd.DataFrame(rows).to_csv(name+".csv",index=False,float_format="%.10g")


if __name__=="__main__":
    run(sys.argv[1],list(map(int,sys.argv[2:])))
