"""Joint proposal evaluation for six *separate* integrals."""
import sys
import time
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp
from scipy.stats import qmc

from atmosphere import LOW, HIGH, START, NAMES, from_unit
from likelihood import experiment, ARMS
from trial import OUT, save


def gpu(thin, batch, job="pack1"):
    if not (jax.config.x64_enabled and jax.default_backend() == "gpu"):
        raise RuntimeError("Use CUDA and enable 64-bit arithmetic")
    model, args = experiment(job=job, thin=thin)
    solve = jax.jit(jax.vmap(model, in_axes=(0, None)))

    def evaluate(p):
        output = []
        for k in range(0, len(p), batch):
            cols = p[k:k+batch]
            pad = batch-len(cols)
            if pad:
                cols = np.pad(cols, ((0, pad), (0,0)), mode="edge")
            output.append(np.asarray(solve(jnp.asarray(cols), args))[:batch-pad])
        y = np.concatenate(output)
        if not np.all(np.isfinite(y)):
            raise ValueError("Non-finite evaluation")
        return y
    return evaluate


def pilot(thin, batch, power):
    t = time.monotonic()
    rng = qmc.Sobol(len(NAMES), scramble=True, seed=115001)
    draws = rng.random_base2(power)
    f = gpu(thin, batch)
    print("loaded", time.monotonic()-t)
    first = f(START[None])
    print("first", first, time.monotonic()-t)
    t = time.monotonic()
    p = from_unit(draws, "all")
    y = f(p)
    seconds = time.monotonic()-t
    z = logsumexp(y, axis=0)-np.log(len(y))
    peak = np.max(y, axis=0)
    ess = 1./(np.exp(2.*(y-z))/len(y)**2).sum(0)
    print("z", z, "peak", peak, "ESS", ess, "ms", seconds*1000./len(y))
    print("best", p[y.argmax(axis=0)])
    np.savez(OUT / "pilot.npz", p=p, logl=y)
    save(OUT / "pilot.json", dict(thin=thin, batch=batch, n=len(y), seconds=seconds, arms=ARMS,
                                  z=z.tolist(), peak=peak.tolist(), ess=ess.tolist()))


if __name__ == "__main__":
    pilot(*map(int, sys.argv[1:]))
