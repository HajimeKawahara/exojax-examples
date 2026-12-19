"""Thermal trial steps with linearized entropy constraints eliminated exactly."""

from types import SimpleNamespace

import numpy as np


def mixed_heating_transform(mask):
    """Difference consecutive radiative flux rows; retain every entropy row."""
    active = np.r_[False, np.asarray(mask, dtype=bool)]
    transform = np.eye(active.size)
    radiative = np.flatnonzero(~active)
    transform[radiative[:-1], radiative[1:]] = -1.
    return transform


def constrained_direction(matrix, residual, dependent, damping):
    """Solve the damped heating system on the linearized entropy manifold.

    Dependent variables are the lower temperatures at active connections.
    Elimination leaves all entropy equations unregularized. Only the reduced
    heating equations receive artificial-time damping. No inverse is formed.
    """
    dependent = np.asarray(dependent, dtype=int)
    free = np.setdiff1d(np.arange(residual.size), dependent)
    constraints = matrix[np.ix_(dependent, dependent)]
    offset = np.linalg.solve(constraints, -residual[dependent])
    coupling = np.linalg.solve(constraints, matrix[np.ix_(dependent, free)])
    cross = matrix[np.ix_(free, dependent)]
    reduced = matrix[np.ix_(free, free)] - cross @ coupling
    forcing = residual[free] + cross @ offset
    scale = np.maximum(np.max(np.abs(reduced), axis=1), np.finfo(float).tiny)
    a, b = reduced / scale[:, None], forcing / scale
    minimum_eigenvalue = float(np.min(np.linalg.eigvals(a).real))
    damping = max(damping, -minimum_eigenvalue + 1e-4)
    step = np.empty_like(residual)
    step[free] = np.linalg.solve(a + damping * np.eye(free.size), -b)
    step[dependent] = offset - coupling @ step[free]
    if not np.all(np.isfinite(step)):
        raise FloatingPointError("Nonfinite constrained thermal direction.")
    return step, damping, minimum_eigenvalue


def relax_constrained(fun, x0, *, jac, bounds, max_nfev, dependent, trace):
    """Use the same model-error test as the radiative pilot, with entropy rows.

    A shrinking radius also bounds nonlinear entropy corrections, which do not
    shrink with the heating damping. The caller must apply native RCE and its
    complementarity tests to any returned seed, including a fixed-mask root.
    """
    x = x0.copy()
    f, matrix = fun(x), jac(x)
    nfev, njev, damping, radius = 1, 1, 1., 1.
    message = "Constrained thermal evaluation budget exhausted"
    while nfev < max_nfev:
        scale = np.maximum(np.max(np.abs(matrix), axis=1), np.finfo(float).tiny)
        step, damping, minimum = constrained_direction(matrix, f, dependent, damping)
        step /= max(1., float(np.max(np.abs(step))) / radius)
        trial = x + step
        row = dict(damping=damping, radius=radius, minimum_reduced_eigenvalue=minimum,
                   max_log_temperature_step=.05 * float(np.max(np.abs(step))))
        trace.append(row)
        if np.any(trial <= bounds[0]) or np.any(trial >= bounds[1]):
            row.update(accepted=False, rejection="temperature_domain")
            damping, radius = 4 * damping, .5 * radius
            if damping > 1e10:
                message = "Temperature domain blocked constrained relaxation"
                break
            continue
        trial_f = fun(trial)
        nfev += 1
        finite = np.all(np.isfinite(trial_f))
        error = (float(np.linalg.norm((trial_f - f - matrix @ step) / scale))
                 / max(float(np.linalg.norm(f / scale)),
                       float(np.linalg.norm(matrix @ step / scale)), 1e-30)
                 if finite else np.inf)
        accepted = finite and error <= .25
        row.update(accepted=bool(accepted), relative_model_error=error if finite else None)
        print(f"constrained thermal trial={nfev} damping={damping:.6g} "
              f"radius={radius:.6g} model_error={error:.6g} accepted={accepted}", flush=True)
        if accepted:
            x, f = trial, trial_f
            matrix = jac(x)
            njev += 1
            if error < .1:
                damping, radius = max(1e-8, .5 * damping), min(1., 2 * radius)
        else:
            damping, radius = 4 * damping, .5 * radius
            if damping > 1e10:
                message = "Nonlinear model error blocked constrained relaxation"
                break
    return SimpleNamespace(status=0, message=message, nfev=nfev, njev=njev)
