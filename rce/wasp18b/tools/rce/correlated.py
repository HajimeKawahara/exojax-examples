"""Fixed spectral covariance for the conditional RCE experiment."""

import numpy as np
from scipy.linalg import solve_triangular


def decorrelate(sigma, normalized_covariance):
    """Return a unit determinant data transform and independent error scales.

    The covariance in physical units is diag(sigma) C diag(sigma). Apply
    the returned matrix to the residual and every spectral Jacobian column.
    Hold it fixed over the entire trajectory, including discarded proposals.
    """
    s, c = np.asarray(sigma, float), np.asarray(normalized_covariance, float)
    if (s.ndim != 1 or not len(s) or c.shape != (len(s), len(s))
            or not np.all(np.isfinite(s) & (s > 0.)) or not np.isfinite(c).all()
            or not np.allclose(c, c.T, rtol=1.e-13, atol=1.e-14)):
        raise ValueError("Invalid fixed spectral covariance")
    lower = np.linalg.cholesky((c+c.T)/2.)*s[:, None]
    errors = lower.diagonal().copy()
    transform = errors[:, None]*solve_triangular(lower, np.eye(len(s)), lower=True)
    if not (np.isfinite(transform).all() and np.all(np.isfinite(errors) & (errors > 0.))):
        raise ValueError("Invalid spectral transformation")
    return transform, errors
