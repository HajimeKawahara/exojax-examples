"""Check the bounded NUTS sampler against a fixed local linear response."""

import jax.numpy as jnp
import numpy as np

from exojax.atm.rce_device_implicit import RceLogProbDiagnostics
from likelihood import log_likelihood


def density(point, depth, jacobian, observed, sigma):
    """Hold the measured tangent fixed. This control never solves the RCE."""
    p, f, j, y, s = map(np.asarray, (point, depth, jacobian, observed, sigma))
    if (p.ndim != 1 or f.ndim != 1 or not p.size or not f.size or j.shape != (f.size, p.size)
            or not f.shape == y.shape == s.shape or not np.all(s > 0)
            or not all(np.isfinite(v).all() for v in (p, f, j, y, s))):
        raise ValueError("Invalid linear reference")
    p, f, j, y, s = map(jnp.asarray, (p, f, j, y, s))

    def value(theta):
        prediction = f + j @ (theta-p)
        return log_likelihood(prediction, y, s), RceLogProbDiagnostics(0, 0, 0)

    return value
