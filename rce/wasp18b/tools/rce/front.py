"""Construct a trial profile with the sharp drop at an intermediate grid node."""

import numpy as np


def translate(t, jac, shift, w):
    """Transport the temperature and a chord matrix on a uniform log grid.

    Preserve the radiative diagonal by shifting row and column together
    wherever the taper has equal values. Each stability row still couples
    exactly the same two adjacent nodes.
    """
    n = len(t)
    k = np.clip(np.arange(n)-shift, 0, n-1)
    h, u = w[None, :], w[:, None]
    a = jac/t
    f = a[:n]
    flux = ((1-np.maximum(u, h))*f + np.minimum(u, h)*f[k[:, None], k]
            + np.maximum(0., u-h)*f[k] + np.maximum(0., h-u)*f[:, k])
    i = np.arange(n-1)
    j = np.clip(i-shift, 0, n-2)
    entropy = np.zeros_like(a[n:])
    for col in (i, i+1):
        v = a[n+i, col]
        entropy[i, col] = v + w[col]*(v[j]-v)
    return t+(t[k]-t)*w, np.vstack((flux, entropy))


def interpolate(pressure, left, right, index):
    """Use square-root interpolation only for the temperature near the turn."""
    t, j = left
    v, k = right
    a, b = (int(1+np.argmin(np.diff(x))) for x in (t, v))
    d = np.diff(np.log(pressure))
    region = d[a-66:b+66]
    if (not 66 < a <= index <= b < len(d)-66 or a == b
            or not np.allclose(region, region[0], rtol=1.e-9, atol=0.)):
        raise ValueError("Need ordered fronts on the same uniform log-pressure interval")
    window = np.clip((65-abs(np.arange(len(t))-index))/50, 0., 1.)
    taper = window**2*(3-2*window)
    ta, ma = translate(t, j, index-a, taper)
    tb, mb = translate(v, k, index-b, taper)
    weight = (index-a)/(b-a)
    trial = ta + weight*(tb-ta)
    matrix = ma + weight*(mb-ma)
    trial[index] = ta[index] + np.sqrt(weight)*(tb[index]-ta[index])
    matrix[:, index] = ma[:, index] + np.sqrt(weight)*(mb[:, index]-ma[:, index])
    return trial, matrix*trial


def correct(trial, matrix, mask, index, evaluate, active_step, accept, record, *, budget=18):
    """Always use a fresh nonlinear evaluation for the acceptance test."""
    x = np.log(trial)
    before = None
    for _ in range(budget):
        t = np.exp(x)
        if not np.max(abs(t-trial)) < 40. or 1+np.argmin(np.diff(t)) != index:
            raise ValueError("The trial left the tested front")
        q = evaluate(x)
        if before is not None:
            dx = x-before[0]
            if np.linalg.norm(dx) > 1.e-7:
                # Broyden's first update uses measured changes on this path.
                matrix = matrix + np.outer(q-before[1]-matrix@dx, dx)/(dx@dx)
        step, mask = active_step(q, matrix, mask)
        error = float(np.max(abs(t*step)))
        ok = bool(accept(x, q, mask) and error <= 2.e-7)
        record(dict(x=x.tolist(), q=q.tolist(), mask=mask.tolist(), error_K=error, converged=ok))
        if ok:
            return t, mask
        before = (x, q)
        x = x + step*min(1., 12./error if error else 1.)
    raise ValueError("Front correction budget exhausted")
