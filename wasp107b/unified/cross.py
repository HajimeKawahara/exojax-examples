"""Predict intervals in a fifth transit using an atmosphere fit to the other four."""
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

import jax
import numpy as np
from scipy.special import softmax, ndtr
from exojax.utils.gpkernel import gpkernel_RBF

from passbands import U, Sample, VISITS, WINDOWS
from solve import best, activity
from trial import digest

assert digest(U/"depot/methods/predictive_grid/predict.py")=="3056cd652f5f68d145a6db4d77ddc5daa61236c5fedde3333c19d88c7c39e765"
sys.path.insert(0,str(U/"depot"))
from methods.predictive_grid.predict import predictive_grid


def cells(k,w):
    for i,ix in enumerate(np.array_split(np.arange(len(w)),5)):
        yield str(i),ix
    for a,b in WINDOWS[k]:
        yield "@"+str(a),np.flatnonzero((w>=a)&(w<=b))
    if k=="SOSS":
        yield "short",np.flatnonzero(w<1.13)
        yield "valley",np.flatnonzero((w>1.15)&(w<1.25))
    if k=="MIRI":
        yield "red",np.flatnonzero(w>11.2)
        yield "edge",np.flatnonzero(w<5.55)


@lru_cache
def noises(errors,law):
    s = np.asarray(errors)
    # A stationary process in units of the tabulated standard errors.
    # Correlation lengths are in detector channels of the released spectrum.
    if law=="reported":
        return [(0.,0.,np.diag(s))]
    lengths = [0.] if law=="white" else [1.,3.,8.]
    candidates = []
    for scale in lengths:
        base = np.eye(len(s)) if not scale else np.asarray(gpkernel_RBF(
            np.arange(len(s),dtype=float),scale,1.,np.zeros(len(s))))
        for amp in (.5,1.,2.,4.):
            c = (np.eye(len(s))+amp**2*base)*np.outer(s,s)
            candidates.append((amp,scale,np.linalg.cholesky(c)))
    return candidates


def test(k,obs,sol,spot,law):
    v = obs.obs[k]
    x = obs.design[k]
    ix = obs.ix[k][v.mask]
    z = sol.y[ix]
    assert sol.p[15+VISITS.index(k)]==0.
    names,indices = zip(*cells(k,v.wave))
    c = activity(abs(spot))[1][ix] if spot else np.zeros_like(z)
    fractions = np.linspace(-.10,.10,9) if spot else np.zeros(1)
    if spot<0:
        fractions = np.arange(3)*.025
    models,options = [],[]
    for frac in fractions:
        m = z*(1.-min(frac,0.)*c)/(1.+max(frac,0.)*c)
        for amp,length,chol in noises(tuple(v.cov.diagonal()**.5),law):
            models.append((m,chol))
            options.append((frac,amp,length))
    prior = np.ones(len(models))/len(models)
    fit = predictive_grid(v.data,x,models,indices,prior)
    record = dict(log_integral=float(np.logaddexp.reduce(fit.log_joint+np.log(prior))),
                  average=(softmax(fit.log_joint)@options).tolist(),blocks={})
    for j,(name,idx) in enumerate(zip(names,indices)):
        weight = np.exp(fit.log_training_weights[:,j])
        errors = np.array([g[j].error.sum() for g in fit.predictions])
        sd = np.sqrt([g[j].covariance.sum() for g in fit.predictions])
        # A signed tail diagnostic of the held-out mean, conditional
        # on the grid and the planet predicted by the other visits.
        lower = weight@ndtr(errors/sd)
        upper = weight@ndtr(-errors/sd)
        record["blocks"][name] = dict(n=len(idx),logp=fit.log_scores[j],
                average=(weight@options).tolist(),ppm=weight@errors/len(idx),
                mean_tail=2*min(lower,upper))
    record["total"] = sum(record["blocks"][str(i)]["logp"] for i in range(5))
    return record


def main(job,visits="MIRI,SOSS,F322W2,F444W",treatments="0,3400,-3400",levels="poly,offset",cut="science"):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    summary = {}
    for level in levels.split(","):
        obs = Sample(level=level,cut=cut,subset=visits.split(","))
        for k in obs.rows:
            for t in map(int,treatments.split(",")):
                sol = best(job,k+"T"+str(abs(t)))
                key = f"{level}_{k}_{t}"
                scores = {law:test(k,obs,sol,t,law) for law in ("reported","white","rbf")}
                summary[key] = dict(temperature=sol.p[1],scores=scores)
                out.with_name("cross.json").write_text(json.dumps(summary,indent=1))
                print(key,sol.p[1],np.round([s["total"] for s in scores.values()],2),flush=True)
    out.write_text(json.dumps(dict(summary="Joint log densities for five blocks in each omitted visit. Condition on four-visit point fits. Training rows alone weight the nuisance grid.")))


if __name__=="__main__":
    main(*sys.argv[1:])
