"""Recycled generalized conjugate residuals for fixed-mask RCE sensitivities."""

import numpy as np
from scipy.linalg import lu_factor, lu_solve


def implicit(temperature, reference, forcing, action, *, budget=36):
    """Solve A X + B = 0 for log-temperature responses, column by column.

    The old matrix is a left preconditioner only. action(x, j) returns the
    fresh joint JVP A x + B[:, j]. The accepted value in every column has
    itself been evaluated. No finite differences enter the iteration.
    """
    t, ref, b = map(np.asarray, (temperature, reference, forcing))
    n = len(t)
    if (t.shape != (n,) or np.any(t <= 0.) or ref.shape != (n, n)
            or b.ndim != 2 or b.shape[0] != n or not b.shape[1]
            or not all(np.isfinite(x).all() for x in (t, ref, b))):
        raise ValueError("Invalid implicit system")
    scales = np.max(abs(ref), axis=1)
    if np.any(scales == 0.):
        raise ValueError("Zero reference row")
    lu, pivot = lu_factor(ref / scales[:, None])
    if np.min(abs(np.diag(lu))) < np.finfo(float).eps:
        raise ValueError("Singular reference")

    def precondition(r):
        return t * lu_solve((lu, pivot), r/scales)

    # Columns of image are orthonormal. Applying diag(T) inv(ref) A
    # to basis / T gives image. Retain this information for later axes.
    basis, image = np.empty((n, 0)), np.empty((n, 0))
    result = np.empty_like(b, dtype=float)
    history = []
    for j, bj in enumerate(b.T):
        target = -precondition(bj)
        while True:
            if len(history) >= budget:
                raise ValueError("Joint JVP budget exhausted")
            projection = image.T @ target
            delta = target - image @ projection
            trial = (basis @ projection + delta) / t
            residual = np.asarray(action(trial.copy(), j))
            if residual.shape != (n,) or not np.all(np.isfinite(residual)):
                raise ValueError("Invalid joint JVP")
            correction = precondition(residual)
            balance = np.max(abs(residual)) / (1.e-10 + 1.e-8*np.max(abs(bj)))
            error = np.max(abs(correction)/(1.e-6 + 1.e-8*abs(t*trial)))
            done = bool(max(balance, error) <= 1.)
            history.append(dict(axis=j, balance=float(balance), correction=float(error), passed=done))
            if done:
                result[:, j] = trial
                break
            # Extract the image of the unprojected increment from the joint
            # residual, then orthogonalize twice to limit loss of accuracy.
            mapped = delta + correction
            for _ in range(2):
                coefficients = image.T @ mapped
                mapped -= image @ coefficients
                delta -= basis @ coefficients
            scale = np.linalg.norm(mapped)
            if not scale > np.finfo(float).eps * max(1., np.linalg.norm(target)):
                raise ValueError("Stagnant response subspace")
            image = np.column_stack((image, mapped / scale))
            basis = np.column_stack((basis, delta / scale))
    return result, history
