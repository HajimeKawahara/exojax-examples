"""Predict one full transit at a time, with the held-out stellar term integrated."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from orthramp import factorize
from scipy.special import logsumexp

from band_forecast import visit
from errors import selected
from marginal import spots
from observations import Observation
from passbands import U, VISITS, WINDOWS
from solve import activity, contamination
from trial import digest

assert digest(U/"depot/methods/conditional_radius/radius.py")=="801787e340239ec1a85bf0c50930b0a0f4982e453eddcb410e3de6a74f43a4ed"
from methods.conditional_radius.radius import check


def point(v,planet,c,f,w):
    # The quiet planet and the stellar direction depend on training alone.
    assert v.project is None and v.mask.all()
    n = len(v.data)
    h = v.white(planet*c)
    unit = h/np.linalg.norm(h)
    z = v.residual(planet)
    d = -f*(planet*c)[:,None]/(1.+np.maximum(f,0.)*c[:,None])
    raw = np.column_stack([z,v.white(d)])
    x = unit@raw
    other = np.asarray(factorize(unit[:,None],noise_std=np.ones(n)).apply(raw))
    np.testing.assert_allclose(raw-unit[:,None]*x,other,atol=1.e-9,rtol=0.)
    q = (other**2).sum(0)
    assert q[1:][f<0.].max()<1.e-12
    p = check(x[0],q[0],n-1,x[1:],q[1:],w)
    ll = w-.5*((x[0]-x[1:])**2+np.sum((other[:,[0]]-other[:,1:])**2,axis=0))
    total = logsumexp(ll)
    return dict(**p._asdict(),axis=x[0],q=q[0],n=n,star=f@np.exp(ll-total),raw=total)


def run(order,*jobs):
    out = Path(os.environ["MCEG_RESULT"])
    f,w = spots(int(order))
    obs = selected("Three-full")
    assert len(obs.data)==3365
    result = {}
    for k in VISITS:
        ix,v = obs.ix[k],obs.obs[k]
        c = activity(3400)[1][ix]
        records,planets = {},[]
        j = 15+VISITS.index(k)
        for src in jobs:
            scores = json.loads((U/src/"scores.json").read_text())
            with np.load(U/src/"fits.npz") as fits:
                for key,r in scores.items():
                    missing = set(VISITS)-set(r["chi"])
                    if k not in missing or missing not in ({k},{"SOSS","G395H"}):
                        continue
                    assert j not in r["free"] and r["status"]>0 and r["optimality"]<20.
                    p = np.array(r["p"])
                    y = fits[key+"_y"]
                    if key.startswith("noiseThree-drop"):
                        np.testing.assert_allclose(
                            [obs.costs(y)[s] for s in r["chi"]],list(r["chi"].values()),
                            atol=1.e-5,rtol=0.)
                    # Neither initial stellar coefficient may affect prediction.
                    a = y/contamination(p,3400)
                    p[j] = 0.
                    y0 = a*contamination(p,3400)
                    np.testing.assert_array_equal(y0[ix],a[ix])
                    np.testing.assert_allclose(np.delete(obs.residual(y),obs.rows[k]),
                        np.delete(obs.residual(y0),obs.rows[k]),atol=1.e-8,rtol=0.)
                    planets.append(a)
                    stats = point(v,a[ix],c,f,w)
                    records[src+"/"+key] = dict(**stats,temperature=p[1],cost=r["cost"],
                        start=r["spread"],windows={})
        if not records:
            continue
        y = np.stack(planets)
        lp,_ = visit(y,ix,v,order=int(order))
        np.testing.assert_allclose(lp,[a["raw"] for a in records.values()],atol=1.e-6,rtol=0.)
        full = lp-.5*(v.logdet+len(v.data)*np.log(2.*np.pi))
        for a,score in zip(records.values(),full,strict=True):
            a["logp"] = score
        for lo,hi in WINDOWS.get(k,[])+dict(F444W=[(4.52,4.82)],MIRI=[(6.30,6.85)]).get(k,[]):
            use = (v.wave<lo)|(v.wave>hi)
            assert not use.all()
            m = Observation(v.data,v.cov,v.wave,mask=use)
            small = visit(y,ix,m,order=int(order))[0]-.5*(m.logdet+use.sum()*np.log(2.*np.pi))
            for a,score in zip(records.values(),full-small,strict=True):
                a["windows"][str(lo)] = score
        print(k,len(records),min(r["combined_p"] for r in records.values()),flush=True)
        result[k] = records
    assert result
    out.with_name("visits.json").write_text(json.dumps(result,allow_nan=False))
    out.write_text(json.dumps(dict(summary="Point forecasts with stellar and calibration priors. The radial test omits atmospheric fit uncertainty. All visits were previously studied.")))


if __name__=="__main__":
    run(*sys.argv[1:])
