"""Allocate new visits to a fixed set of feature measurements on WASP-107 b."""
from itertools import product
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import norm

from allocation import choose
from repeat import separate
from repeat_levels import level, read, spectra, U


def records(jobs):
    groups,names,y,old = zip(*spectra(jobs))
    ref = read("uLevelRepeatExtended","levels")
    assert len(names)==76 and ref["planets"]==dict(zip(names,groups))
    stars = dict(np.load(U/"uIP/stellar.npz"))
    state = stars,np.stack(y,axis=1),np.stack(old,axis=1)
    data,weights = {},{}
    for k in ("F444W","MIRI","native","means","sing"):
        d,sd,p = level(k,*state,weights)
        other,s,l = level(k,*state,weights,reverse=True)
        np.testing.assert_allclose([d,*sd],[-other,*s])
        np.testing.assert_allclose(p[:,2:],-l[:,2:])
        bounds = np.stack((-l[:,:2],p[:,:2]))
        assert np.all(bounds[0]<=bounds[1])
        data[k] = d,sd,bounds
    with np.load(U/"uLevelRepeatExtended/weights.npz") as f:
        for k,v in weights.items():
            np.testing.assert_allclose(v,f[k],atol=1.e-8)
    for k in data:
        d,s,b = data[k]
        if k not in ("F444W","MIRI"):
            x,y,a = data["F444W"]
            d,s,b = x+d,np.hypot(y,s),a+b
        r = ref["tests"][k+"/3"]
        np.testing.assert_allclose([d,*s,*b[1].max(0)],
                                   [r["data"],*r["sd"],r["feasible"],r["upper"]])
    return data


def test(data,keys,rho,fraction,outer,extend=False):
    limit = 40 if fraction==1. else 80
    d,sd,b = map(np.stack,zip(*(data[k] for k in keys)))
    i = np.arange(len(keys))
    bank = np.hstack([b[i,c,:,int(outer)] for c in product((0,1),repeat=len(keys))])
    scale = sd.max(1)
    terms = [(np.array([[v/s]]),y[None,:]/s) for v,y,s in zip(d,bank,scale)]
    need = (norm.isf(.01)+norm.ppf(.81))/fraction
    extra = {}
    if extend:
        assert len(keys)==2
        pair = separate(d[:,None],bank,np.diag(scale**2),tol=1.e-7)
        extra.update(single=[pair.gap,pair.upper])
        if pair.gap**2>rho*need**2:
            n = max(1,int(np.ceil((1.-rho)/((pair.gap/need)**2-rho))))
            assert pair.gap*np.sqrt(n/(1.+rho*(n-1.)))>=need-1.e-9
            extra["equal"] = n
            limit = max(limit,min(800,2*n))
    menu = np.indices((limit+1,)*len(keys)).reshape(len(keys),-1).T
    menu = menu[(menu.sum(1)<=limit)&(menu.sum(1)>0)]
    effective = menu/(1.+rho*(menu-1.))
    fit = choose(terms,effective,menu.sum(1),need,tol=1.e-6,steps=400)
    result = dict(status=fit.status,calls=fit.evaluations,maximum=limit,**extra)
    if fit.index is None:
        if rho:
            sol = separate(d[:,None],bank,np.diag(rho*scale**2),tol=1.e-6)
            result.update(limit=[sol.gap,sol.upper],required=need)
        return result
    n = menu[fit.index]
    e = effective[fit.index]
    w = np.concatenate(fit.weights)*np.sqrt(e)/scale
    variance = (w[:,None]*sd)**2/np.where(e>0.,e,1.)[:,None]
    np.testing.assert_allclose(variance.max(1).sum(),1.,atol=1.e-7)
    assert np.all(w[n==0]==0.)
    top = (w@bank).max()
    gap = w@d-top
    np.testing.assert_allclose(gap,fit.gap,atol=1.e-7)
    high = np.where(w[:,None]>0.,b[:,1,:,int(outer)],b[:,0,:,int(outer)])
    np.testing.assert_allclose((w@high).max(),top,atol=1.e-7)
    cut = top+norm.isf(.01)
    power = norm.cdf((top+fraction*gap-cut)/np.sqrt(variance.sum(0)))
    assert min(power)>.81-1.e-7
    result.update(visits=n,weights=w,data=w@d,upper=top,gap=gap,power=power,
                  cut=cut,lower=fit.lower_cost,variance=variance.sum(0))
    return result


def run(*jobs):
    out = Path(os.environ["MCEG_RESULT"])
    data = records(jobs)
    table = {}
    for g,rho,f in product(("pair","native","means","sing"),(0.,.05),(1.,.5)):
        keys = ["F444W","MIRI"]+([] if g=="pair" else [g])
        label = f"{g}/{rho}/{f}"
        result = {k:test(data,keys,rho,f,k=="outer")for k in ("outer","inner")}
        table[label] = result
        print(label,[(v["status"],v.get("visits"),v.get("limit")) for v in result.values()],flush=True)
        out.with_name("plans.json").write_text(json.dumps(table,default=lambda x:x.tolist(),allow_nan=False))
    out.write_text(json.dumps(dict(summary="Conditional repeat of the selected levels. Counts are F444W, MIRI and optionally G395H. Weights apply to the signed levels on each instrument.")))


if __name__=="__main__":
    run(*sys.argv[1:])
