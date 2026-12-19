"""Equal-tail checks for the three-parameter linear control with uniform bounds."""

from itertools import product

import numpy as np
from scipy.special import ndtr, roots_legendre


def _normal_mass(left, right):
    # Use the survival function on the positive half-line.
    a = np.where(left > 0., -right, left)
    b = np.where(left > 0., -left, right)
    return ndtr(b)-ndtr(a)


def marginal_cdf(means, covariance, lower, upper, truth, *, order):
    """Return Gaussian box masses and the three marginal CDFs at known inputs.

    Integrate both composition axes with a split at the input point. Given
    that pair, each irradiation integral is univariate. Check convergence
    by repeating at a higher order before classifying intervals.
    """
    mean, cov, lo, hi, ref = map(lambda v: np.asarray(v, dtype=float),
                                (means, covariance, lower, upper, truth))
    if (mean.ndim != 2 or mean.shape[1] != 3 or not len(mean)
            or ref.shape not in ((3,), mean.shape) or cov.shape != (3, 3)
            or lo.shape != (3,) or hi.shape != (3,) or not (hi > lo).all()
            or not all(np.isfinite(x).all() for x in (mean, cov, lo, hi, ref))
            or not np.allclose(cov, cov.T, atol=0., rtol=1.e-10)
            or not ((lo <= ref) & (ref <= hi)).all()):
        raise ValueError("Invalid three-dimensional control")
    factor = np.linalg.cholesky(cov)
    beta = np.linalg.solve(cov[:2, :2], cov[:2, 2])
    sd = factor[2, 2]
    nodes, weights = roots_legendre(order)
    nodes = (nodes + 1.)/2.
    norm = 8.*np.pi*factor[0, 0]*factor[1, 1]
    rule = np.outer(weights, weights)/norm
    refs = np.broadcast_to(ref, mean.shape)
    mass, cdf = np.zeros(len(mean)), np.zeros_like(mean)
    for pos in range(0, len(mean), 48):
        batch = slice(pos, pos+48)
        m, p = mean[batch], refs[batch]
        for a, b in product((0, 1), repeat=2):
            left = np.where([a, b], p[:, :2], lo[:2])
            widths = np.where([a, b], hi[:2], p[:, :2])-left
            x, y = ((left-m[:, :2])[:, :, None]+widths[:, :, None]*nodes).transpose(1, 0, 2)
            x, y = x[:, :, None], y[:, None, :]
            u = x/factor[0, 0]
            v = (y-factor[1, 0]*u)/factor[1, 1]
            w = np.prod(widths, axis=1)[:, None, None]*rule*np.exp(-.5*(u*u+v*v))
            loc = m[:, 2, None, None]+beta[0]*x+beta[1]*y
            z = (p[:, 2, None, None]-loc)/sd
            low = np.sum(w*_normal_mass((lo[2]-loc)/sd, z), axis=(1, 2))
            high = np.sum(w*_normal_mass(z, (hi[2]-loc)/sd), axis=(1, 2))
            total = low+high
            mass[batch] += total
            if not a:
                cdf[batch, 0] += total
            if not b:
                cdf[batch, 1] += total
            cdf[batch, 2] += low

    if not (np.isfinite(mass) & (mass > 0.) & (mass <= 1.+1.e-6)).all():
        raise ValueError("Unresolved box mass")
    return mass, cdf/mass[:, None]
