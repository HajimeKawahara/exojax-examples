"""Bounded parameter continuation from an explicit, converged anchor."""

from dataclasses import dataclass

import numpy as np


FIELDS = ("temperature", "bottom_temperature", "convective_mask")


@dataclass(frozen=True)
class ParameterPathResult:
    state: object
    parameters: np.ndarray
    reached: bool
    stop_reason: str


def follow_parameter_path(solver, anchor_parameters, anchor_state, target, *,
                          accept, on_start, on_stage, on_step,
                          initial_step=.25, minimum_step=1 / 128,
                          max_attempts=24):
    """Bisect failed parameter steps; carry only independently accepted roots.

    The path is a straight line in the caller's coordinates. Every invocation
    starts at the supplied anchor. A failed trial never replaces that anchor,
    and the solver's original seed is restored even if a callback interrupts.
    ``accept(state, parameters)`` must check the independent physical audit.
    Successful intermediate points are never reported as target solutions.
    """
    origin, target = map(lambda p: np.asarray(p, dtype=float),
                         (anchor_parameters, target))
    if (origin.ndim != 1 or target.shape != origin.shape
            or not np.all(np.isfinite([origin, target]))):
        raise ValueError("Require finite, matching parameter vectors.")
    if not 0 < minimum_step <= initial_step <= 1:
        raise ValueError("Require 0 < minimum_step <= initial_step <= 1.")
    if (not isinstance(max_attempts, (int, np.integer))
            or isinstance(max_attempts, bool) or max_attempts < 1):
        raise ValueError("max_attempts must be a positive integer.")
    if not (bool(anchor_state.converged) and int(anchor_state.status) == 0
            and bool(anchor_state.domain_valid) and bool(anchor_state.physics_valid)):
        raise ValueError("Parameter continuation requires a converged anchor.")
    original_seed = solver.initial_state
    accepted_state, fraction, step = anchor_state, 0., initial_step
    state, parameters = anchor_state, origin.copy()
    try:
        for index in range(max_attempts):
            trial = min(1., fraction + step)
            parameters = target.copy() if trial == 1. else origin + trial * (target - origin)
            solver.initial_state = tuple(getattr(accepted_state, field) for field in FIELDS)
            on_start(index, parameters, fraction, trial)
            returned = solver.run(parameters, on_stage=on_stage)
            state = returned.state
            converged = bool(state.converged) and int(state.status) == 0
            valid = converged and bool(accept(state, parameters))
            on_step(index, parameters, returned, valid)
            if valid:
                accepted_state, fraction = state, trial
                if fraction == 1.:
                    return ParameterPathResult(state, parameters, True, "converged")
                step = min(2 * step, 1. - fraction)
            else:
                step *= .5
                if step < minimum_step:
                    return ParameterPathResult(state, parameters, False, "minimum_step")
        return ParameterPathResult(state, parameters, False, "attempt_budget_exhausted")
    finally:
        solver.initial_state = original_seed
