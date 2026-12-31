"""Independent shared physical integration points for repeated synthetic fits."""
import sys
import time

import jax
import jax.numpy as jnp
from nautilus import Sampler
import numpy as np
from scipy.special import logsumexp
from scipy.stats import qmc

from atmosphere import F_INDEX, NAMES, load_band, illuminate, from_unit
from likelihood import likelihood, measure
from injections import Pairs
from trial import OUT, save, digest


def proposal(thin=4, beta=.5):
    truth = Pairs()
    # Average likelihood over one design-noise realization broadens C to 2 C.
    # Mix noisy-neighborhood proposals without multiplying native and mean fits.
    scenarios = ("minimum", "flat", "strong", "spot")
    ys = [truth.sample(0, case, 1, False) for case in scenarios]
    pieces, inputs = [], []
    for i,b in enumerate("GS"):
        (_, _, forward), data = load_band(b, "pack1", thin)
        fun, (_, matrices) = likelihood(b, truth.data[b])
        y = jnp.asarray(np.concatenate([x[i] for x in ys]))
        pieces.append((forward, fun, F_INDEX[b]))
        inputs.append((data, matrices, y))

    def one(p, inputs):
        terms = []
        for (f, l, idx), (data, mats, y) in zip(pieces, inputs, strict=True):
            model = illuminate(f(p, data), data[-1], p[9], p[idx])
            vals = jax.vmap(lambda obs:l(model, (obs, mats)))(y)
            terms.append(vals)
        g, s = terms
        i = jnp.asarray([0,3])
        return beta*jnp.concatenate((g[i, 0], (g+s)[i, 0], g[:3, 1], (g+s)[:3, 1]))

    fast = jax.jit(jax.vmap(one, in_axes=(0, None)))
    def evaluate(u):
        p = from_unit(u, "all")
        return np.concatenate([np.asarray(fast(jnp.asarray(p[k:k+8]), inputs)) for k in range(0,len(p),8)])
    return evaluate


def main(seed, live, goal, thin, beta):
    begin = time.monotonic()
    evaluate = proposal(thin, beta)
    pilot = evaluate(qmc.Sobol(len(NAMES), seed=seed+7000).random_base2(14))
    shifts = -(logsumexp(pilot, axis=0)-np.log(len(pilot))).round(2)
    print("balance", shifts)
    calls = len(pilot)

    def target(x):
        nonlocal calls
        calls += len(x)
        values = evaluate(x)
        if not np.isfinite(values).all():
            raise ValueError("Invalid simulation proposal")
        if calls % 16384 == 0:
            print(calls, round(time.monotonic()-begin,1))
        return (logsumexp(values+shifts, axis=1), *values.T)
    sampler = Sampler(lambda u:u, target, n_dim=len(NAMES), n_live=live, n_batch=256,
                      vectorized=True, n_networks=2, seed=seed, resume=False)
    ok = sampler.run(f_live=.008, n_eff=goal, n_like_max=2000000-len(pilot)-255, discard_exploration=True)
    if not ok or calls > 2000000:
        raise ArithmeticError("Simulation compute limit")
    x, w, lp, blobs = sampler.posterior(return_blobs=True)
    base = w+sampler.log_z-lp
    terms = np.column_stack([blobs[k] for k in blobs.dtype.names])
    np.testing.assert_allclose(base, np.repeat(sampler.shell_log_v-np.log(sampler.shell_n),
                                               sampler.shell_n), atol=1.e-8, rtol=0.)
    mass = terms+base[:,None]
    z = logsumexp(mass, axis=0)
    weights = np.exp(mass-z)
    info = dict(seed=seed, calls=calls, thin=thin, beta=beta, n=len(x), shifts=shifts.tolist(),
                ess=(1./np.sum(weights**2, axis=0)).tolist(), z=z.tolist(),
                seconds=time.monotonic()-begin)
    file = OUT / "all.npz"
    np.savez(file, p=from_unit(x,"all"), guide=terms, log_base=base)
    info.update(sha256=digest(file))
    print(info)
    save(OUT / "samples.json", {"all":info})


if __name__ == "__main__":
    main(*map(int, sys.argv[1:5]), float(sys.argv[5]))
