"""Fixed-anchor predictors for entropy RCE with a changing convective set.

q contains n radiative fluxes minus internal flux and n-1 stability excesses.
Only evaluated nonlinear states may establish convergence. No previous
trajectory point is used as the seed for another call.
"""

import numpy as np


def active_step(q, jacobian, mask):
    """Solve the affine complementarity problem by changing violated rows."""
    n = len(mask) + 1
    q, jacobian, mask = np.asarray(q), np.asarray(jacobian), np.asarray(mask)
    if q.shape != (2*n-1,) or jacobian.shape != (2*n-1, n) or mask.shape != (n-1,) or mask.dtype != bool:
        raise ValueError("Invalid equilibrium coordinates")
    seen = set()
    for _ in range(16):
        key = mask.tobytes()
        if key in seen:
            raise ValueError("Cycling linearized active set")
        seen.add(key)
        rows = np.r_[0, np.where(mask, np.arange(n, 2*n-1), np.arange(1, n))]
        a = jacobian[rows]
        scale = np.max(abs(a), axis=1)
        if not np.all(np.isfinite(scale) & (scale > 0)):
            raise ValueError("Degenerate active row")
        dx = np.linalg.solve(a / scale[:, None], -q[rows] / scale)
        end = q + jacobian @ dx
        if not np.isfinite(end).all():
            raise ValueError("Nonfinite affine residual")
        # Active convection requires F_rad <= F_int. An inactive face
        # requires a non-positive entropy excess. The top stays radiative.
        new = np.where(mask, end[1:n] <= 0, end[n:] > 0)
        if np.array_equal(new, mask):
            return dx, mask
        mask = new
    raise ValueError("Unresolved affine active set")


def predict(anchor, parameters):
    """Return a candidate, allowing the active set to differ from the anchor."""
    q = anchor.q + anchor.forcing @ (parameters - anchor.p)
    dx, active = active_step(q, anchor.jac, anchor.mask)
    return anchor.x + dx, active


def correction_path(anchor, parameters, evaluate, accepted, max_shift, *, budget=16):
    """Yield the complete nonlinear chord iteration, failing on lost support.

    Only the predictor and preconditioner use the original derivatives.
    The caller evaluates the unchanged radiation and chemistry at each point.
    """
    x, mask = predict(anchor, parameters)
    for _ in range(budget):
        t = np.exp(x)
        if not np.all(np.isfinite(t)) or np.max(abs(t - anchor.t)) >= max_shift:
            raise ValueError("Local branch guard reached")
        q = evaluate(x, parameters)
        dx, current = active_step(q, anchor.jac, mask)
        error = float(np.max(abs(t * dx)))
        done = bool(accepted(x, q, current) and error <= 2.e-8)
        yield dict(x=x.tolist(), q=q.tolist(), mask=current.tolist(), error_K=error, converged=done)
        if done:
            return
        x, mask = x + dx, current
    raise ValueError("Branch correction budget exhausted")
