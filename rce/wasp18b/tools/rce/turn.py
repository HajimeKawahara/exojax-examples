"""Local continuation of an RCE profile through a turning point.

Exchange one log temperature for log irradiation in the linear correction.
All acceptance decisions use the original nonlinear column, including the
equation at the prescribed temperature. This diagnostic is independent of
the transition kernel and never assigns a branch probability.
"""

import numpy as np


def correct(seed, p, jac, forcing, index, fixed, active_step, evaluate, accept,
            record, *, budget=16):
    """Correct at fixed temperature, or at fixed parameters if fixed is None."""
    x0, q0, p0, mask = seed
    x, p, a = x0.copy(), p.copy(), jac.copy()
    if fixed is not None:
        if not np.isfinite(fixed) or fixed <= 0:
            raise ValueError("Invalid continuation temperature")
        x[index] = np.log(fixed)
        a[:, index] = forcing
    q = q0 + jac @ (x-x0) + forcing * (p[-1]-p0[-1])
    dx, mask = active_step(q, a, mask)
    for _ in range(budget):
        if fixed is not None:
            p[-1] += dx[index]
            dx[index] = 0.
        x = x + dx
        q = evaluate(x, p)
        dx, mask = active_step(q, a, mask)
        error = abs(dx * np.exp(x))
        irradiation = 0.
        if fixed is not None:
            error[index] = 0.
            irradiation = abs(dx[index])
        ok = bool(accept(x, q, mask) and error.max() <= 2.e-7 and irradiation <= 2.e-10)
        record(dict(x=x.tolist(), q=q.tolist(), parameters=p.tolist(), mask=mask.tolist(),
                    error_K=float(error.max()), log_step=float(irradiation), converged=ok))
        if ok:
            return x, q, p, mask
    raise ValueError("Continuation correction budget exhausted")


def partner(states, jac, forcing, index):
    """Predict a second root at one measured endpoint's irradiation.

    Use a three-point derivative of the nonlinear remainder to refine only
    the nearly singular column of the preconditioner. Stay between the two
    measured levels of irradiation. The new root needs a separate solve.
    """
    x, q, p, _ = (np.stack(values) for values in zip(*states, strict=True))
    y = x[:, index]
    if (len(states) != 3 or not np.all(np.diff(y) > 0) or not np.all(p[:, :-1] == p[0, :-1])
            or p[1, -1] <= max(p[0, -1], p[2, -1])):
        raise ValueError("No interior irradiation maximum in the measured triple")
    i = 0 if p[0, -1] <= p[2, -1] else 2
    delta = (q-q[i]) - (x-x[i]) @ jac.T - np.outer(p[:, -1]-p[i, -1], forcing)
    remainder = np.gradient(delta, y, axis=0, edge_order=2)[i]
    improved = jac.copy()
    improved[:, index] += remainder
    return states[i], p[2-i], improved
