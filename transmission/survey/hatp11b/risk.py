"""Anticipate weight collapse using synthetic outcomes from competing forecasts."""
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import cholesky
from scipy.special import logsumexp

from forecast import mixture
from likelihood import ARMS
from posterior import sample_model, fitted_draws, interval
from power import accumulate
from predict import density, geometry, prepare_z, joint_score
from trial import WORK, OUT, save, digest

SEED = 4119050


def future(model, design, n):
    rng = np.random.default_rng(SEED)
    p = np.zeros((len(model["temp"]),10))
    p[:,9] = model["temp"]
    chol = cholesky(design["covariance"],lower=True)
    observations = []
    for k in (2,3):
        pred = sample_model(rng,p,model["planet"],model["colors"],model["logw"][:,k],
                            "G",n,validation=True)
        m, _ = fitted_draws(rng,pred,design,"G",True,validation=True)
        observations.append(m+rng.normal(size=m.shape) @ chol.T)
    return np.vstack(observations)


@jax.jit
def summarize(ll, weights):
    def one(w):
        x = ll+w
        a = x.max(1)
        z = jnp.exp(x-a[:,None])
        return jnp.column_stack((a+jnp.log(z.sum(1)), 2.*a+jnp.log((z*z).sum(1)), a))
    # A single run can contribute zero mass on an entire block.
    return jax.vmap(one, in_axes=1, out_axes=1)(weights)


def score(y, data, model, shift=0, matched=False, order=6):
    proj = geometry(data,"H",shift,matched)
    z = prepare_z(proj, y)
    for part in proj:
        part.source = jnp.asarray(part.source)
        part.matrix = jnp.asarray(part.matrix)
    nodes, gl = np.polynomial.legendre.leggauss(order)
    w, run = model["logw"], model["runs"]
    # Every block belongs to one integration. Combine only finite terms.
    normal = {r:logsumexp(w[run==r],axis=0) for r in np.unique(run)}
    pooled = None
    replicas = {}
    colors = jnp.asarray(model["colors"])
    for r in normal:
        group = np.flatnonzero(run==r)
        single = None
        for start in range(0,len(group),512):
            idx = group[start:start+512]
            planet = jnp.asarray(model["planet"][idx],dtype=float)
            temp = jnp.asarray(model["temp"][idx])
            total = None
            for f, weight in zip(.1*(nodes+1.), .5*gl, strict=True):
                ll = sum(density(proj,z,planet,temp,jnp.full(len(idx),f),colors))+np.log(weight)
                total = ll if total is None else jnp.logaddexp(total,ll)
            single = accumulate(single,np.asarray(summarize(total,jnp.asarray(w[idx]))))
        pooled = accumulate(pooled,single)
        replicas[int(r)] = single[...,0]-normal[r]
    scores = np.stack([pooled[...,0], *replicas.values()])
    if not np.all(np.isfinite(scores)):
        raise ArithmeticError("Invalid integration")
    delta = scores[...,1::2]-scores[...,::2]
    ess = np.exp(2.*pooled[...,0]-pooled[...,1])
    peak = np.exp(pooled[...,2]-pooled[...,0])
    if not shift:
        check = joint_score(y[0],proj,model["planet"],model["temp"],model["colors"],w,order)
        for k, stat in (("delta",delta[0,0]),("ess",ess[0]),("peak",peak[0])):
            np.testing.assert_allclose(check[k][-1],stat,atol=1.e-7,rtol=1.e-8)
    return delta, ess, peak


def main(job, n):
    begin = time.monotonic()
    model, _ = mixture(job)
    with np.load(WORK / "design1/nominal.npz") as f:
        design = dict(f)
    y = future(model,design,n)
    delta, ess, peak = score(y,design,model)
    out = dict(seed=SEED, n=n, arms=ARMS, role="synthetic only", generators={})
    extras = {}
    print("primary", np.round(interval(delta[0]),4), round(time.monotonic()-begin,1))
    for sign in (-8,8):
        for kind in ("matched","shifted"):
            key = kind+str(sign)
            extras[key] = score(y,design,model,sign,kind=="matched")[0][0]
            print(key, np.round(interval(extras[key]),4), round(time.monotonic()-begin,1))
    for j, source in enumerate(("BS","NS")):
        i = slice(j*n,(j+1)*n)
        d = delta[0,i]
        spread = np.ptp(delta[1:,i],axis=0)
        dep = d[:,1]-d[:,0]
        fail = ((ess[i]<200.) | (peak[i]>.05))
        controls = {str(s):extras["matched"+str(s)][i,1]-extras["shifted"+str(s)][i,1] for s in (-8,8)}
        row = dict(q=interval(d).tolist(), difference=interval(dep).tolist(), mean=d.mean(0).tolist(),
                   se=(d.std(0,ddof=1)/np.sqrt(n)).tolist(), positive=(d>0.).mean(0).tolist(),
                   ess05=np.quantile(ess[i],.05,axis=0).tolist(), peak95=np.quantile(peak[i],.95,axis=0).tolist(),
                   fail200=fail.mean(0).tolist(), spread95=np.quantile(spread,.95,axis=0).tolist(),
                   controls={k:interval(v).tolist() for k,v in controls.items()},
                   pass_both=float(np.mean(np.all(np.stack(list(controls.values()))>0,axis=0))))
        print(source,row)
        out["generators"][source] = row
    np.savez(OUT/"simulated.npz", delta=delta, ess=ess, peak=peak, example=y[0], **extras)
    out.update(sha256=digest(OUT/"simulated.npz"), seconds=time.monotonic()-begin)
    save(OUT/"risk.json",out)


if __name__ == "__main__":
    main(sys.argv[1],int(sys.argv[2]))
