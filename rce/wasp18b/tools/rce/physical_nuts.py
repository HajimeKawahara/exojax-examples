"""Evaluate a NUTS trajectory with an external RCE solver.

The CPU calls the provider at the requested point only. A missing equilibrium
raises a request and stops evaluation. Replaying the fixed key after adding
the exact result continues the same tree without substituting a likelihood.
"""

import jax
import jax.numpy as jnp
import numpy as np
from numpyro.util import control_flow_prims_disabled

from exojax.atm.rce_device_implicit import RceLogProbDiagnostics
from likelihood import log_likelihood
from nuts import run_chain


class NeedEvaluation(Exception):
    def __init__(self, theta):
        self.theta = np.asarray(theta).copy()
        super().__init__(f"Missing physical evaluation at {self.theta.tolist()}")


def trajectory(evaluate, observed, sigma, lower, upper, initial, **settings):
    """Use a certified spectrum and its total physical Jacobian at every leaf."""
    return _trajectory(evaluate, observed, sigma, lower, upper, initial, settings)


def _trajectory(evaluate, observed, sigma, lower, upper, initial, settings, combine_pair=None):
    """Share host evaluation and replay for one spectrum or a certified pair."""
    observed, sigma = np.asarray(observed), np.asarray(sigma)
    if (observed.ndim != 1 or not observed.size or sigma.shape != observed.shape
            or not np.all(np.isfinite(observed) & np.isfinite(sigma) & (sigma > 0))):
        raise ValueError("Invalid observations or errors")
    paired = combine_pair is not None
    shape = (2, observed.size) if paired else observed.shape
    visited, events = [], []

    def forward(theta):
        point = np.asarray(theta)
        # Only the single-branch certificate includes rounded endpoints.
        inside = ((lower < point) & (point < upper) if paired
                  else (lower <= point) & (point <= upper))
        if not np.all(np.isfinite(point) & inside):
            raise ValueError("Outside the shared open box" if paired else "Out-of-domain physical request")
        prediction, jac = map(np.asarray, evaluate(point))
        if (prediction.shape != shape or jac.shape != (*shape, point.size)
                or not np.all(np.isfinite(prediction)) or not np.all(np.isfinite(jac))):
            raise ValueError("Incomplete pair of spectra or responses" if paired
                             else "Invalid physical spectrum or total response")
        visited.append(point.tolist())
        return jnp.asarray(prediction), jnp.asarray(jac)

    @jax.custom_vjp
    def spectrum(theta):
        return forward(theta)[0]

    def backward(jac, cotangent):
        # Keep the original contraction order for exact trajectory replay.
        if paired:
            return (jnp.einsum("bi,bij->j", cotangent, jac),)
        return (jac.T @ cotangent,)

    spectrum.defvjp(forward, backward)

    def density(theta):
        # The provider must raise on an invalid solve or derivative certificate.
        ll = log_likelihood(spectrum(theta), observed, sigma)
        ok = RceLogProbDiagnostics(0, 0, 0)
        return combine_pair(theta, ll, ok) if paired else (ll, ok)

    # The external calculation may require a separate, memory-bounded GPU job.
    # Keep control flow on the host so a missing leaf cannot be traced through.
    with jax.disable_jit(), control_flow_prims_disabled():
        try:
            run_chain(density, lower, upper, initial, report=events.append, **settings)
        except NeedEvaluation as request:
            return dict(status="pending", visited=visited, requested=request.theta.tolist(), events=events)
    if events[-1]["evaluations"] != len(visited):
        raise ValueError("Incomplete trajectory trace")
    return dict(status="complete", visited=visited, events=events)
