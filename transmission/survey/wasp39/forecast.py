"""Choose filters and calibrate their conditional predictions before release."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

from detail import Detail
from likelihood import training
from measure import CASES
from posterior import mixtures, MODELS
from run import WORK, digest

ALPHA = .01/5
N_INJECT = 65536


def filters(detail, det, difference):
    delta = detail(difference)
    unit = delta/np.linalg.norm(delta,axis=1,keepdims=True)
    vectors = [unit]
    for lag in (-8,8):
        shifted = np.zeros_like(difference)
        for d in np.unique(det):
            idx = np.flatnonzero(det==d)
            src, dst = idx[:-abs(lag)], idx[abs(lag):]
            if lag < 0:
                src,dst = dst,src
            shifted[:,dst] = delta[:,src]*detail.e[src]
        v = detail(shifted)
        v -= unit * (v*unit).sum(1,keepdims=True)
        vectors.append(v/np.linalg.norm(v,axis=1,keepdims=True))
    return np.stack(vectors,axis=1)


def threshold(x, w, alpha=ALPHA):
    return brentq(lambda c: w @ ndtr(x-c)-alpha,x.min()-10.,x.max()+10.)


def inject(rng,x,w):
    index = rng.choice(len(w),size=N_INJECT,p=w)
    return x[index]+rng.standard_normal(N_INJECT)


def forecasts(out, jobs):
    data = training()
    d = Detail(data)
    n = len(d.e)
    mean, ess, z = [], [], []
    for name, p, g, fit in mixtures(jobs,n):
        mean.append(np.exp(fit.log_weights.T)@g)
        z.append(fit.log_z)
        ess.append(fit.ess)
        print(name,np.round(fit.log_z,2),np.round(fit.ess),flush=True)
    mean = np.array(mean)
    f = np.array([filters(d,data["det"],mean[0]-m) for m in mean[1:]])
    np.testing.assert_allclose(d(f*d.e),f,atol=1.e-10,rtol=0.)
    np.testing.assert_allclose(np.sum(f**2,axis=-1),1.,atol=1.e-10,rtol=0.)
    np.testing.assert_allclose((f[:,:,0:1]*f[:,:,1:]).sum(-1),0.,atol=1.e-10,rtol=0.)
    rng = np.random.default_rng(5310)
    rows, cache = [], {}
    for i,(name, p, g, fit) in enumerate(mixtures(jobs,n)):
        weights = np.exp(fit.log_weights)
        if i==0:
            full = (g @ (f/d.e).reshape(-1,n).T).reshape(len(g),*f.shape[:-1])
            wfull = weights
            cache.update(full=full,wfull=wfull)
            continue
        null = (g @ (f[i-1,:,0]/d.e).T)
        cache[f"null_{name}"] = null
        cache[f"weight_{name}"] = weights
        for j,case in enumerate(CASES):
            a, b = null[:,j], full[:,i-1,j,0]
            w0,w1 = weights[:,j], wfull[:,j]
            cut = threshold(a,w0)
            power = w1 @ ndtr(b-cut)
            fp = np.mean(inject(rng,a,w0)>cut)
            tp = np.mean(inject(rng,b,w1)>cut)
            distance = w1@b - w0@a
            np.testing.assert_allclose(distance,np.linalg.norm(d(mean[0,j]-mean[i,j])),atol=1.e-8)
            assert abs(tp-power)<.015 and abs(fp-ALPHA)<.0012
            rows.append([name,case,distance,cut-w0@a,power,fp,tp])
    with (out/"power.csv").open("x") as stream:
        writer = csv.writer(stream,lineterminator="\n")
        writer.writerow(("gas","case","mean_distance","critical","power","null_rate","recovery"))
        writer.writerows(rows)
    np.savez(out/"forecast.npz",means=mean,filters=f,z=z,ess=ess,**cache)
    (out/"freeze.json").write_text(json.dumps(dict(
        jobs={j:digest(WORK/j/"replay.json") for j in jobs},
        models=MODELS,cases=CASES,alpha=ALPHA,n_inject=N_INJECT,
        files={p:digest(out/p) for p in ("power.csv","forecast.npz")}),indent=2))


if __name__ == "__main__":
    forecasts(Path(os.environ["W39_JOB"]),sys.argv[1:])
