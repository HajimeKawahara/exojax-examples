"""Prepare stable temperature seeds with the equilibrium entropy operator."""

import numpy as np
from scipy.optimize import isotonic_regression


def target(entropy, active, capacity):
    """Fit decreasing entropies and keep every active group isentropic.

    Capacity is proportional to layer mass times temperature. The massless
    bottom has no weight and can follow its last interior cell.
    """
    s, mask, c = map(np.asarray, (entropy, active, capacity))
    if (s.ndim != 1 or s.size < 2 or mask.shape != s[:-1].shape or mask.dtype != bool
            or c.shape != mask.shape or not np.all(np.isfinite(s))
            or not np.all(np.isfinite(c) & (c > 0))):
        raise ValueError("Invalid entropy projection")
    starts = np.r_[0, np.flatnonzero(~mask[:-1])+1]
    weights = np.add.reduceat(c, starts)
    means = np.add.reduceat(s[:-1]*c, starts)/weights
    levels = isotonic_regression(means, weights=weights, increasing=False).x
    bottom = levels[-1] if mask[-1] else min(levels[-1], s[-1])
    return np.r_[np.repeat(levels, np.diff(np.r_[starts, len(c)])), bottom]


def project(temperature, active, mass, divisor, evaluate, *, iterations=10):
    """Solve for each entropy using dS/dlog(T) at fixed elemental abundances.

    The returned prediction still needs radiative and convective flux checks.
    """
    t = np.asarray(temperature, float)
    if np.shape(divisor) != t[:-1].shape or not np.all(np.isfinite(divisor) & (np.asarray(divisor) > 0)):
        raise ValueError("Invalid stability scale")
    history = []
    for _ in range(iterations):
        if not np.all(np.isfinite(t) & (t > 0)):
            raise ValueError("Invalid temperature")
        s, cp = map(np.asarray, evaluate(t))
        if (s.shape != t.shape or cp.shape != t.shape or not np.all(np.isfinite(s))
                or not np.all(np.isfinite(cp) & (cp > 0))):
            raise ValueError("Invalid equilibrium entropy or heat capacity")
        if not history:
            desired = target(s, active, mass*t[:-1])
            mask = np.diff(desired) == 0
        change = (desired-s)/cp
        q = np.diff(s)/divisor
        error = float(np.max(np.where(mask, abs(q), q), initial=0.))
        history.append(dict(error=error, max_entropy_error=float(np.max(abs(desired-s))),
                            step_K=float(np.max(abs(t*change)))))
        if error <= 1.e-8 and history[-1]["max_entropy_error"] <= 1.e-7:
            return t, s, mask, history
        t = t*np.exp(change)
    raise ValueError("Entropy projection did not converge")
