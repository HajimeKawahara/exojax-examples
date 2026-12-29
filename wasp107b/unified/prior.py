"""Cross-visit calibration scale comparison for the four external bandpasses."""
import json
import os
from pathlib import Path
import sys

import jax
import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import multivariate_normal

from cross import cells, noises
from passbands import U, Sample, VISITS
from solve import best, activity
from trial import digest

assert digest(U/"depot/methods/gaussian_scale_path/scale_path.py")=="12d6f5716f6318de08eaaa047aa9dff76ac9b4440c638bbb73d1b2da5bceec72"
from methods.gaussian_scale_path.scale_path import scale_path
from methods.shared_evidence.integrals import summarize

WIDTHS = np.array([0.,75.,150.,300.,600.,1200.])
FRAC = np.arange(-4,5)*.025


def scores(data,design,predictions,chol):
    n,m = predictions.shape
    raw = np.column_stack((data[:,None]-predictions,design))
    white = solve_triangular(chol,raw,lower=True)
    g,logdet = scale_path(white.T@white,m,WIDTHS)
    volume = logdet+2*np.log(chol.diagonal()).sum()+n*np.log(2*np.pi)
    out = -.5*(g.diagonal(axis1=1,axis2=2)+volume[:,None])
    return out


def evaluate(k,obs,sol,law):
    v = obs.obs[k]
    ix = obs.ix[k][v.mask]
    assert sol.p[15+VISITS.index(k)]==0.
    c = activity(3400)[1][ix,None]
    y = sol.y[ix,None]*(1.-np.minimum(FRAC,0.)*c)/(1.+np.maximum(FRAC,0.)*c)
    design = obs.design[k]
    test = dict(cells(k,v.wave))
    allrows = np.arange(len(v.data))
    retained = [allrows]+[np.setdiff1d(allrows,x) for x in test.values()]
    values,grid = [],[]
    for a,b,L in noises(tuple(v.cov.diagonal()**.5),law):
        C = L@L.T
        lp = [scores(v.data[r],design[r],y[r],np.linalg.cholesky(C[np.ix_(r,r)])) for r in retained]
        for i in [0,3,5]:
            ref = multivariate_normal.logpdf(v.data-y[:,i],cov=C+WIDTHS[i]**2*design@design.T)
            np.testing.assert_allclose(ref,lp[0][i,i],rtol=1.e-9,atol=1.e-7)
        values.append(np.asarray(lp).reshape(len(lp),-1).T)
        grid.extend((a,b,w,f) for w in WIDTHS for f in FRAC)
    table = np.asarray(grid)
    ll = np.vstack(values)
    cases = {}
    for radius in (.05,.10):
        for scale in (None,0.,150.,300.,600.):
            use = np.abs(table[:,3])<=radius
            if scale is not None:
                use &= table[:,2]==scale
            s = summarize(ll[use]-np.log(use.sum()))
            per = s.log_z[0]-s.log_z[1:]
            cases[f"{radius}_{scale}"] = dict(logp=s.log_z[0],blocks=dict(zip(test,per)),
                      total=per[:5].sum(),average=(np.exp(s.log_weights[:,0])@table[use]).tolist())
    return cases


def run(job="uExcluded2",which="F322W2,F444W,SOSS,MIRI",tag="T3400"):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    result = {}
    for k in which.split(","):
        sol = best(job,k+tag if tag=="T3400" else "omit"+k+tag)
        for cut in (["science","full"] if k=="MIRI" else ["science"]):
            obs = Sample(subset=(k,),level="poly",cut=cut)
            record = {}
            for law in ("reported","white","rbf"):
                record[law] = evaluate(k,obs,sol,law)
                c = record[law]["0.05_None"]
                print(k,cut,law,round(c["total"],2),np.round(c["average"],3),flush=True)
            result[k+cut] = record
            out.with_name("prior.json").write_text(json.dumps(result))
    out.write_text(json.dumps(dict(summary="Proper predictive scores given a four-visit atmosphere. Normalized noise, stellar and continuum grids. Check against direct solves.")))


if __name__=="__main__":
    run(*sys.argv[1:])
