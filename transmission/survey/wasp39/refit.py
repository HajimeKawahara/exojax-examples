"""Post-release proposals for contrasts with few effective draws in the forecast."""
import json
import os
from pathlib import Path
import sys
import time

import jax
import numpy as np
from scipy.special import logsumexp

from detail import Detail
from fit import STEPS
from likelihood import Binned
from model import load, MODELS, NAMES, transform
from posterior import draws
from run import digest, WORK
from sample import integrate
from score import read_forecast
from sensitivity import opened


def projectors(filters, detail):
    """Whiten the five correlated directions separately for each wavelength case."""
    f = filters[:,:,0].swapaxes(0,1)
    white = np.linalg.solve(np.linalg.cholesky(f@f.swapaxes(1,2)),f)
    np.testing.assert_allclose(white@white.swapaxes(1,2),np.tile(np.eye(5),(3,1,1)),atol=1.e-10)
    np.testing.assert_allclose(detail(white*detail.e),white,atol=1.e-10,rtol=0.)
    return white


def compressed(g, detail, y, white):
    """Log density relative to zero signal on the projected coordinates."""
    terms = []
    for f in white:
        u = g@(f/detail.e).T
        terms.append(u@(f@y)-.5*np.einsum("ij,ij->i",u,u))
    return np.column_stack(terms)


def refit(lock, block, seed, live, goal, *models):
    out = Path(os.environ["W39_JOB"])
    start = time.monotonic()
    jobs, f = read_forecast(WORK/lock)
    root,t = opened()
    initial = json.loads((root/"estimates.json").read_text())
    binned, d = Binned(t), Detail(t)
    y = d(t["yG"])
    idx = {"narrow":[0],"wide":[1,2]}[block]
    white = projectors(f["filters"],d)[idx]
    measured = white@y
    forward,args = load("G",STEPS[:1],("optG1",)) if block=="narrow" else load(steps=STEPS)
    predict = jax.jit(forward)
    results = {}
    for name in models:
        _,base,mu,ll,_ = draws(jobs,name)
        gain = compressed(mu[:,:len(y)],d,y,white)
        z5 = logsumexp((base+ll)[:,idx]+gain,axis=0)
        z = np.asarray(initial[name]["z"]).reshape(2,3)[:,idx].ravel()
        shifts = -np.round(np.r_[z,z5],1)
        del mu
        def evaluate(u):
            spec = tuple(map(np.asarray,predict(transform(u,name),args)))
            b = binned(spec)[idx]
            v = d(spec[0])
            w = white@v
            full = v@(y-.5*v)
            compact = (w*(measured-.5*w)).sum(1)
            return np.concatenate((b,b+full,b+compact)), []

        rng_seed = int(seed)+MODELS.index(name)
        print("Start",name,shifts,flush=True)
        run = integrate(evaluate,shifts,len(NAMES)-(name!="all"),seed=rng_seed,n_live=int(live),
                        n_eff=int(goal),checkpoint=out/f"{name}.h5")
        s = run.sampler
        x,w,q = s.posterior()
        np.testing.assert_array_equal(x,run.points)
        volume = w+s.log_z-q
        np.testing.assert_allclose(volume,np.repeat(s.shell_log_v-np.log(s.shell_n),s.shell_n),
                                   atol=1.e-8,rtol=0.)
        est = run.estimate
        path = out/f"{name}.npz"
        np.savez(path,p=transform(x,name),log_base=volume,
                 guide=(est.log_weights+est.log_z-volume[:,None])[:,:len(idx)])
        results[name] = dict(block=block,z=est.log_z[:len(idx)].tolist(),seed=rng_seed,
            joint=est.log_z.tolist(),ess=est.ess.tolist(),peak=est.peak.tolist(),shifts=shifts.tolist(),
            calls=s.n_like,n=len(x),sha256=digest(path),steps=STEPS)
        print("Done",name,s.n_like,len(x),np.round(est.log_z,3),np.round(est.ess),
              round(time.monotonic()-start,1),flush=True)
        (out/"sampling.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    refit(*sys.argv[1:])
