"""Predict the full G395H residual using the four-visit atmospheric distribution."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from orthramp import factorize
from scipy.special import logsumexp, ndtr
from scipy.stats import ncx2

from band_forecast import estimate, summarize
from marginal import EXTERNAL, spots
from passbands import layout, spec, U
from solve import activity, best
from whole_visits import check, point


def coordinates(mode,origin,y,f,detail=None):
    # Compress the same stellar spectra as in band_forecast, keeping the
    # planet shift separate to avoid subtracting large quadratic forms.
    if detail is None:
        v = spec(mode)
        ix = layout()[0]["Sing" if mode=="sing" else "G395H"]
        c = activity(3400)[1][ix,None]
        ref = origin[ix]
        h = v.white(v.observe(ref*c[:,0]))
        unit = h/np.linalg.norm(h)
        residual = v.residual(ref)
        op = v.white(v.observe(np.eye(len(ix))))
    else:
        v,op,h = detail[:3]
        ix = detail[3] if len(detail)==4 else layout()[0]["G395H"][v.mask]
        c = activity(3400)[1][ix,None]
        ref = origin[ix]
        unit = op@v.cov@h
        np.testing.assert_allclose(unit@op,h,rtol=0.,atol=1.e-9)
        np.testing.assert_allclose(unit@unit,1.,rtol=0.,atol=1.e-9)
        residual = op@(v.data-ref)
    x = unit@residual
    proj = factorize(unit[:,None],noise_std=np.ones(len(unit)))
    r2 = float(np.sum(np.asarray(proj.apply(residual))**2))
    np.testing.assert_allclose(r2,residual@residual-x*x,atol=1.e-9,rtol=0.)
    delta = -f*c/(1.+np.maximum(f,0.)*c)
    left,s,right = np.linalg.svd(delta,full_matrices=False)
    left,right = left[:,:8],s[:8,None]*right[:8]
    np.testing.assert_allclose(left@right,delta,atol=1.e-12,rtol=0.)
    R = np.vstack([np.ones_like(f),right])
    axis,energy = [],[]
    for i in range(0,len(y),48):
        a = y[i:i+48,ix,None]
        z = op@np.concatenate([a-ref[:,None],a*left],axis=2)
        level = unit@z
        z -= unit[:,None]*level[:,None,:]
        gram = z.transpose(0,2,1)@z
        axis.append(level@R)
        energy.append(np.sum((gram@R)*R,axis=1))
    m,b = np.vstack(axis),np.vstack(energy)
    assert b.min()>-1.e-7
    for j in (0,len(y)//2,len(y)-1):
        sub = np.linspace(0,len(f)-1,9,dtype=int)
        changes = y[j,ix,None]*(1.+delta[:,sub])-ref[:,None]
        mat = v.white(v.observe(changes)) if detail is None else op@changes
        np.testing.assert_allclose(m[j,sub],unit@mat,rtol=0.,atol=1.e-8)
        q = (np.asarray(proj.apply(mat))**2).sum(0)
        np.testing.assert_allclose(b[j,sub],q,rtol=1.e-9,atol=1.e-7)
    return x,r2,len(unit)-1,m,np.maximum(0.,b)


def diagnose(x,q,d,m,b,lw,w,pi,labels):
    z = x-m
    logp = w-.5*z*z
    def mix(a):
        return np.log(np.sum(np.exp(w)*a,axis=1))
    with np.errstate(divide="ignore"):
        terms = np.stack([np.zeros(len(m)),mix(ndtr(z)),mix(ndtr(-z)),
            logsumexp(logp,axis=1),
            logsumexp(logp+np.log(ncx2.cdf(q,d,b)),axis=1),
            logsumexp(logp+np.log(ncx2.sf(q,d,b)),axis=1)],axis=1)
    rec = {}
    for j,k in enumerate(labels):
        r = check(x,q,d,m.ravel(),b.ravel(),(lw[:,j,None]+w).ravel())
        masses,cov = estimate(terms+lw[:,j,None]+np.log(pi[:,None]),pi)
        t = summarize(masses)
        den = [0,0,0,0,3,3]
        p = np.exp(t.log_z-t.log_z[den])
        np.testing.assert_allclose([p[1],p[4],2*min(p[1:3]),2*min(p[4:])],r[:4],
            atol=1.e-10,rtol=0.)
        error = np.sqrt(np.maximum(0.,np.diag(cov)+np.diag(cov)[den]-2*cov[np.arange(6),den]))
        keep = [0,1 if p[1]<.5 else 2,3,4 if p[4]<.5 else 5]
        ok = t.ess[keep].min()>=100 and t.peak[keep].max()<.1 and error[keep].max()<.1
        rec[k] = dict(**r._asdict(),ess=t.ess.tolist(),peak=t.peak.tolist(),
                      selection=error.tolist(),used=keep,supported=bool(ok))
    return rec


def run(order,anchor,modes,*sources):
    out = Path(os.environ["MCEG_RESULT"])
    f,w = spots(int(order))
    key = "noise"+anchor+"-omitG395HCS2+loss285+limited"
    fit = best("uNoG"+anchor,key)
    assert fit.p[15]==0.
    origin = fit.y
    result = {}
    for src in sources:
        ref = json.loads((U/src/"reference.json").read_text())
        assert ref["labels"]==list(EXTERNAL)
        with np.load(U/src/"draws.npz") as a:
            pi = a["pi"][a["take"]]
            lw,y = a["lw"],a["y"]
        for mode in modes.split(","):
            x,q,d,m,b = coordinates(mode,origin,np.vstack([origin,y]),f)
            base = check(x,q,d,m[0],b[0],w)
            if mode=="all":
                ix = layout()[0]["G395H"]
                v = point(spec(mode),origin[ix],activity(3400)[1][ix],f,w)
                np.testing.assert_allclose(base,[v[k] for k in base._fields],rtol=0.,atol=1.e-8)
            m,b = m[1:],b[1:]
            rec = diagnose(x,q,d,m,b,lw,w,pi,EXTERNAL)
            result[src+"/"+mode] = dict(axis=x,q=q,d=d,point=base._asdict(),values=rec)
            print(src,mode,np.round([r["combined_p"] for r in rec.values()],6),
                  [r["supported"] for r in rec.values()],flush=True)
            out.with_name("shape.json").write_text(json.dumps(result,allow_nan=False))
    out.write_text(json.dumps(dict(summary="Residual size with atmospheric and stellar uncertainty from four visits. Check both runs and tail support before interpretation.")))


if __name__=="__main__":
    run(*sys.argv[1:])
