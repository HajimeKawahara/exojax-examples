"""Separate residual power in measured means and extra modes on each detector."""
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, orth, solve_triangular

from forecast import ROOT,read
from model import START,SCALE
from observations import inputs,Observation,total
from retrieval import Fit


def assess(q,h,n,rng):
    # The fitted directions remove at most rank(h) dimensions. Nonunit
    # eigenvalues of the residual covariance are 1 - eigenvalues of h.
    v = np.linalg.eigvalsh(h)
    assert v.min()>-1.e-7 and v.max()<1.+1.e-7
    sim = rng.chisquare(n-len(v),250000)+rng.chisquare(1.,(250000,len(v)))@(1.-v)
    return dict(n=n,q=q,df=n-v.sum(),scale=np.sqrt(q/(n-v.sum())),
                interval=np.quantile(sim,[.00625,.99375]).tolist(),
                p=2.*(1+min(np.sum(sim>=q),np.sum(sim<=q)))/(1+len(sim)))


def run():
    out = Path(os.environ["MCEG_RESULT"])
    g,y = inputs(),np.load(ROOT/"score/released.npy")
    rng = np.random.default_rng(107405)
    noise = read("errors/fits.npz")
    rows,metrics = {},{}
    for key in ("correlated","base","formal","broad","ld"):
        fit = (Fit.read(read("isoNative/fits.npz"),"uniform") if key=="correlated" else
               Fit.read(noise,key+"_uniform"))
        obs = Observation(y,total(g,key),g["wave"],mask=g["use"])
        z = obs.residual(fit.y)
        np.testing.assert_allclose(z@z,fit.chi)
        r = np.r_[z,(fit.p[10:12]-START[10:12])/SCALE[10:12],0.]
        j = fit.jac*SCALE[fit.free]
        u = orth(j,rcond=10.*max(j.shape)*np.finfo(float).eps)
        assert np.allclose(j[-1],0.)
        r -= u@(u.T@r)
        if key=="correlated":
            check = json.loads((ROOT/"diagNative/residuals.json").read_text())
            np.testing.assert_allclose(r@r,check["joint"]["value"],rtol=1.e-8)
        physical = obs.L@np.column_stack([r[:-3],u[:-3]])
        entry = rows[key] = dict(log_likelihood=obs.logp(fit.y)-.5*fit.penalty,joint=r@r)
        for i in range(2):
            take = obs.d==i
            m = g["b"][(g["bwave"]>3.77)==i][:,g["use"]]
            assert np.max(abs(m[:,~take]))==0.
            b = m[:,take]
            c = obs.cov[np.ix_(take,take)]
            def gram(a,cov):
                x = solve_triangular(cholesky(cov,lower=True),a,lower=True)
                return x[:,0]@x[:,0],x[:,1:].T@x[:,1:]
            q,h = gram(physical[take],c)
            v,t = gram(b@physical[take],b@c@b.T)
            arm = "NRS"+str(i+1)
            entry[arm] = {"means":assess(v,t,len(b),rng),
                          "additional":assess(q-v,h-t,int(take.sum())-len(b),rng)}
            print(key,arm,[(k,round(a["scale"],4),round(a["p"],5)) for k,a in entry[arm].items()],flush=True)
            metrics[key+"_"+arm] = dict(value=entry[arm]["additional"]["scale"],unit="rms ratio")
    out.with_name("power.json").write_text(json.dumps(rows,indent=2))
    out.write_text(json.dumps(dict(summary="Detector noise calibration and fit by scale. Four simultaneous checks per covariance.",
                                   metrics=metrics)))


if __name__=="__main__":
    run()
