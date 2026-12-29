"""Project the existing 64 line tests on the same local residual space."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from orthramp import factorize
from scipy.stats import chi2

from omnibus import clean, conditional, filters, joint_check, profile, selected, tests, U
from orthogonal import line_pairs


def run(*items, count=1000000, seed=1507834):
    assert count > 0 and count % 25000 == 0
    out = Path(os.environ["MCEG_RESULT"])
    obs,op = conditional()
    names,V,c,*_ = clean(obs,op)
    keys,W = line_pairs(obs,names,V,c)
    coef = np.linalg.solve(c[:8,:8],V[:8]@obs.cov@W.T)
    pos = keys.index("H2O-CH4")
    ref = "uPairPoints"
    if items[0].startswith("points="):
        ref = items[0].split("=",1)[1]
        items = items[1:]
    known = json.loads((U/ref/"point.json").read_text())["tests"]
    results = {}
    for item in items:
        law,job,tags,grids = item.split("/")
        source = job.split("+")[0]
        visit = selected(law+"-full")
        C = filters(visit,obs,V[:8],tests(obs,law,""))[:8]
        np.testing.assert_allclose(C@C.T,c[:8,:8],atol=1.e-8)
        for tag in tags.split(","):
            label = "noise"+law+"-full"+tag
            d,f,m = profile(job,label,visit)
            k,r,u,_,_ = joint_check.basis(d,f,label)
            np.testing.assert_allclose(r@r,m["cost"],atol=1.e-6)
            fit = factorize(u,noise_std=np.ones(len(r)))
            x = np.asarray(fit.apply(C.T))
            cov = x.T@x
            np.testing.assert_allclose(cov,C@C.T-(C@u)@(C@u).T,atol=1.e-8)
            scale = np.sqrt(np.diag(coef.T@cov@coef))
            b = coef/scale
            rng = np.random.default_rng(seed)
            sim = np.empty(count)
            for i in range(0,count,25000):
                draw = rng.multivariate_normal(np.zeros(8),cov,25000)
                sim[i:i+len(draw)] = np.max(abs(draw@b),axis=1)
            sim.sort()
            for grid in grids.split(","):
                z = r.copy()
                key = source+"/"+k
                if grid!="-":
                    with np.load(U/grid/"forecasts.npz") as a:
                        z[:-2] = d.residual(a[key])
                    key = grid+"/"+key
                fixed = z@C.T@coef
                np.testing.assert_allclose(fixed[pos],known[key]["contrast"],atol=1.e-7)
                np.testing.assert_allclose(max(abs(fixed)),abs(known[key]["score"]),atol=1.e-7)
                line = np.asarray(fit.apply(z))@x
                np.testing.assert_allclose(line,C@(z-u@(u.T@z)),atol=1.e-7)
                values = line@b
                j = np.argmax(abs(values))
                tail = (1.+count-np.searchsorted(sim,abs(values[j])))/(1.+count)
                result = dict(peak=keys[j],score=values[j],contrast=values[pos],tail=tail,
                         sd=scale[pos],eight=chi2.sf(line@np.linalg.solve(cov,line),8),
                         width=sim[int(.95*count)],rank=u.shape[1])
                name = job+"/"+key
                assert name not in results
                results[name] = result
                print(name,np.round([result["eight"],values[pos],tail],6),flush=True)
    out.with_name("local.json").write_text(json.dumps(dict(
        tests=results,count=count),allow_nan=False))
    out.write_text(json.dumps(dict(summary="Local residual variation for the existing 64 line tests. Check refined grids, Jacobians and camera laws.")))


if __name__=="__main__":
    run(*sys.argv[1:])
