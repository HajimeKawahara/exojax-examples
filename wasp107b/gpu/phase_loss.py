"""How surprising is the bin-origin effect conditional on the measured means?"""
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky

from criteria import rate
from forecast import ROOT, read
from observations import Conditional, inputs, total
from phase import observations


def run():
    out = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    y = np.load(ROOT/"score/released.npy")
    np.testing.assert_allclose(g["b"]@y,g["u"],rtol=0.,atol=1.e-6)
    states = read("superfineIso/depths.npz")
    ref = read("isoMeans/fits.npz")
    c = total(g,"correlated")
    obs = dict(observations(g,c))
    names = ["published_edges"]+["shift"+str(i) for i in range(1,10)]
    cond = Conditional(g,c,g["use"])
    rng = np.random.default_rng(1074021)
    report,metrics = {},{}
    for gas in ("CH4","CO","H2O"):
        alt = "no"+gas
        u,v = ([states[k] for k in ("uniform",alt)] if alt in states else
               [ref[k+"_y"] for k in ("uniform",alt)])
        # The difference between two fixed log likelihood ratios is linear
        # in y. Condition all ten projections on the same original means.
        w = np.stack([obs[k].project.T@obs[k].solve(obs[k].observe(u-v)) for k in names])
        w = w[1:]-w[:1]
        x = w@(y-.5*(u+v))
        for i,k in enumerate(names):
            o = obs[k]
            o.data = o.observe(y)
            z = o.logp(u)-o.logp(v)
            if i==0:
                base = z
            else:
                np.testing.assert_allclose(z-base,x[i-1],atol=1.e-6)
        assert np.all(w[:,~g["use"]]==0.)
        local = w[:,g["use"]]
        R = local@cond.cov@local.T
        noise = cholesky(R,lower=True)@rng.normal(size=(len(w),250000))
        row = report[gas] = dict(original=base,shifts=x.tolist(),sd=np.sqrt(np.diag(R)).tolist())
        for key,p in (("present",u),("omitted",v)):
            mean = local@(cond.mean(p)-.5*(u+v)[g["use"]])
            z = (x-mean)/np.sqrt(np.diag(R))
            sim = noise+mean[:,None]
            a = rate(np.max(abs(noise)/np.sqrt(np.diag(R))[:,None],axis=0)>=np.max(abs(z)))
            b = rate(np.ptp(np.vstack([sim,np.zeros(sim.shape[1])]),axis=0)>=np.ptp(np.r_[x,0.]))
            row[key] = dict(expectation=mean.tolist(),z=z.tolist(),peak=a,span=b)
            print(gas,key,"shift extrema",x.min(),x.max(),"peak",max(abs(z)),a["estimate"],"span",b["estimate"],flush=True)
            metrics[gas+"_"+key] = dict(value=a["estimate"],unit="conditional tail")
    out.with_name("phase.json").write_text(json.dumps(report,indent=2))
    out.write_text(json.dumps(dict(summary="Fixed-state change of log ratios over nine origins given the original 528 means. Exploratory.",metrics=metrics)))


if __name__=="__main__":
    run()
