"""Repeat the fixed line-contrast checks with archived time scores."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import chi2
from orthramp import factorize

from detail import arrays, conditional, U
from noise import chunks
from observations import total
from orthogonal import clean


def changes(h,obs,bins):
    records = {}
    for name,lo,hi in (("all",0,10),("blue",3.184,3.236),("core",3.28,3.36)):
        keep = (obs.wave>=lo)&(obs.wave<=hi)
        x = np.zeros_like(h)
        if name=="all":
            x = obs.cov@h
        else:
            a = bins[:,keep]
            proj = factorize(a[np.any(a!=0.,1)].T,noise_std=np.ones(keep.sum()))
            x[keep] = np.asarray(proj.adjoint(proj.apply(h[keep])))
            x /= x@h
        np.testing.assert_allclose(h@x,1.)
        np.testing.assert_allclose(bins@x,0.,atol=1.e-7)
        records[name] = dict(n=int(keep.sum()),rms=np.sqrt(np.mean(x[keep]**2)),
                            max=np.max(abs(x)),norm=np.linalg.norm(obs.white(x)))
    return records


def run(*jobs):
    out = Path(os.environ["MCEG_RESULT"])
    g,_,_,_ = arrays()
    obs,op = conditional()
    names,w,c,_,_ = clean(obs,op)
    b = np.linalg.solve(c[:8,:8],c[:8,:11])
    np.testing.assert_allclose(b.T@w[:8],w[:11],atol=1.e-10)
    effect = {names[i]:changes(w[i],obs,op.bins) for i in (3,9)}
    h = np.zeros((8,len(g["wave"])))
    h[:,obs.mask] = w[:8]
    cov = {}
    for law in ("correlated","base","formal","broad","ld"):
        cov[law] = h@total(g,law)@h.T
    np.testing.assert_allclose(cov["correlated"],c[:8,:8],atol=1.e-8)
    extra = h@(total(g,"correlated")-g["cov"])@h.T
    shared = h@g["shared"]
    extra += shared@shared.T
    times = h@np.load("work/noise2/scores.npz")["score"]
    for n in (1,10,20,40,80):
        x = chunks(times,n)
        cov["time"+str(n)] = (1131./1128.)*(x@x.T)+extra

    results = {}
    rows = {}
    for job in jobs:
        a = json.loads((U/job/"tests.json").read_text())
        assert a["names"]==names[:11] and not set(a["tests"])&set(rows)
        rows.update(a["tests"])
    z = np.array([r["z"] for r in rows.values()])
    np.testing.assert_allclose(z[:,:8]@b,z,atol=1.e-8)
    rng = np.random.default_rng(134875)
    draw = rng.normal(size=(250000,8))
    for name,m in cov.items():
        root = np.linalg.cholesky(m)
        sd = np.sqrt(np.diag(b.T@m@b))
        v = z/sd
        peak = np.max(abs(v),axis=1)
        sim = np.sort(np.max(abs(draw@(root.T@b)/sd),axis=1))
        tail = (1+len(sim)-np.searchsorted(sim,peak))/(1.+len(sim))
        q = np.sum(np.linalg.solve(root,z[:,:8].T)**2,axis=0)
        if name=="correlated":
            np.testing.assert_allclose(q,[r["q"] for r in rows.values()],atol=1.e-8)
        p = chi2.sf(q,8)
        print(name,np.round(sd[[3,9]],3),round(sim[int(.95*len(sim))],3),flush=True)
        results[name] = dict(cov=m.tolist(),sd=sd.tolist(),threshold=sim[int(.95*len(sim))],
                             tails=np.column_stack((p,tail,v[:,3],v[:,9])).tolist())
    result = dict(names=names[:11],changes=effect,keys=list(rows),tests=results,
                  fields=["joint","max","CH4","CH4Only"])
    out.with_name("noise.json").write_text(json.dumps(result))
    out.write_text(json.dumps(dict(summary="Unconditional sensitivity of specified line patterns to five covariance choices and five time-score block widths. Do not reuse as new conditional fits.")))


if __name__=="__main__":
    run(*sys.argv[1:])
