"""Two coexisting equilibria conditional on explicit, finite B-to-A log odds."""

import jax
import jax.numpy as jnp

from exojax.atm.rce_device_implicit import LogProbStatus, RceLogProbDiagnostics


def marginalize(a, b, log_odds):
    """Mix two complete log likelihoods, each with RCE diagnostics.

    Both branches must be supported and successfully evaluated. The caller
    supplies the physical prior odds, possibly parameter dependent, and adds
    the parameter prior just once outside the mixture.
    """
    (la, da), (lb, db) = a, b
    if any(jnp.ndim(v) for v in (la, lb, log_odds, da.status, db.status)):
        raise ValueError("Sum all bins separately within each branch first")
    value = jnp.logaddexp(la+jax.nn.log_sigmoid(-log_odds), lb+jax.nn.log_sigmoid(log_odds))
    finite = jnp.isfinite(la) & jnp.isfinite(lb) & jnp.isfinite(log_odds) & jnp.isfinite(value)
    first = da.status != LogProbStatus.ACCEPTED
    status, primal, derivative = (jnp.where(first, x, y) for x, y in zip(da, db))
    status = jnp.where((status == LogProbStatus.ACCEPTED) & ~finite, LogProbStatus.NONFINITE_LOG_PROB, status)
    return jnp.where(status == LogProbStatus.ACCEPTED, value, jnp.nan), RceLogProbDiagnostics(
        status, primal, derivative)
