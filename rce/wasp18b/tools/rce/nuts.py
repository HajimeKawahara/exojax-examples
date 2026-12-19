"""NumPyro NUTS for a guarded log likelihood under a uniform box prior.

The event stream covers every leapfrog evaluation, including warmup and
proposals the tree did not retain. Any solver or gradient failure invalidates
the run. A reporter should persist events before returning.
"""

import jax
import jax.numpy as jnp
from jax.experimental import io_callback
import numpy as np
from numpyro.infer.hmc import hmc

from exojax.atm.rce_device_implicit import LogProbStatus


def box(z, lower, upper):
    """Return physical parameters and the normalized uniform prior in z."""
    theta = lower + (upper - lower) * jax.nn.sigmoid(z)
    log_prior = jnp.sum(jax.nn.log_sigmoid(z) + jax.nn.log_sigmoid(-z))
    return theta, log_prior


def transformed(log_prob, lower, upper):
    """The guarded callback returns log likelihood without a box constant."""
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    if (lower.ndim != 1 or not lower.size or lower.shape != upper.shape
            or not np.all(np.isfinite(lower) & np.isfinite(upper) & (lower < upper))):
        raise ValueError("Require finite ordered vector bounds")

    def target(z):
        theta, prior = box(z, lower, upper)
        value, diagnostics = log_prob(theta)
        return -(value + prior), diagnostics

    return target


def local_metric(spectral_jacobian, sigma, lower, upper):
    """Inverse Fisher curvature at the midpoint plus transformed prior curvature."""
    response = np.asarray(spectral_jacobian) * ((np.asarray(upper) - lower) / 4)
    weighted = response / np.asarray(sigma)[:, None]
    return np.linalg.inv(weighted.T @ weighted + 0.5 * np.eye(weighted.shape[1]))


def run_chain(log_prob, lower, upper, initial, *, seed, warmup, draws, report,
              inverse_mass=None, step_size=.4, target_accept=.85, max_depth=8):
    """Run one chain with a fixed metric and step size adaptation in warmup."""
    if not jax.config.x64_enabled:
        raise ValueError("RCE checks require JAX_ENABLE_X64=1")
    if warmup < 0 or draws < 1 or max_depth < 1 or not 0 < target_accept < 1 or not step_size > 0:
        raise ValueError("Invalid NUTS settings")
    target = transformed(log_prob, lower, upper)
    lower, upper, initial = map(lambda x: np.asarray(x, float), (lower, upper, initial))
    if initial.shape != lower.shape or not np.all((lower < initial) & (initial < upper)):
        raise ValueError("Start strictly inside the box")
    if inverse_mass is None:
        inverse_mass = np.eye(len(initial))
    inverse_mass = np.asarray(inverse_mass, float)
    if (inverse_mass.shape != (len(initial), len(initial)) or not np.all(np.isfinite(inverse_mass))
            or not np.allclose(inverse_mass, inverse_mass.T)):
        raise ValueError("Require a symmetric finite metric")
    np.linalg.cholesky(inverse_mass)
    counts = np.zeros(len(LogProbStatus), int)
    failures = []

    def observe(z, diagnostics, finite):
        status = LogProbStatus(int(diagnostics.status))
        counts[status] += 1
        if status != LogProbStatus.ACCEPTED or not bool(finite):
            failures.append(dict(status=status.name, primal=int(diagnostics.primal_status),
                                 derivative=int(diagnostics.derivative_status), finite=bool(finite),
                                 z=[float(x) if np.isfinite(x) else None for x in np.asarray(z)]))

    def evaluate(z):
        (energy, diagnostics), grad = jax.value_and_grad(target, has_aux=True)(z)
        finite = jnp.isfinite(energy) & jnp.all(jnp.isfinite(grad))
        io_callback(observe, None, z, diagnostics, finite, ordered=True)
        ok = finite & (diagnostics.status == LogProbStatus.ACCEPTED)
        return jnp.where(ok, energy, jnp.inf), jnp.where(ok, grad, 0.)

    # Supply the very same first derivatives inspected above to velocity Verlet.
    @jax.custom_vjp
    def potential(z):
        return evaluate(z)[0]

    potential.defvjp(evaluate, lambda grad, cotangent: (cotangent * grad,))
    initialize, step = hmc(potential_fn=potential, algo="NUTS")
    z0 = np.log(initial - lower) - np.log(upper - initial)
    state = initialize(jnp.asarray(z0), warmup, step_size=step_size, dense_mass=True,
                       inverse_mass_matrix=jnp.asarray(inverse_mass), adapt_mass_matrix=False,
                       adapt_step_size=warmup > 0, target_accept_prob=target_accept,
                       max_tree_depth=max_depth, rng_key=jax.random.PRNGKey(seed))
    advance = jax.jit(step)
    evaluations = 0
    for index in range(warmup + draws + 1):
        if index:
            state = advance(state)
        jax.block_until_ready(state)
        jax.effects_barrier()
        evaluations += int(state.num_steps) if index else 1
        if failures or counts.sum() != evaluations:
            report(dict(event="invalid", index=index, counts=counts.tolist(), expected=evaluations,
                        failures=failures))
            raise RuntimeError("Incomplete or invalid RCE evaluations. Discard the entire chain.")
        theta, _ = box(state.z, lower, upper)
        report(dict(event="initial" if not index else "warmup" if index <= warmup else "draw",
                    index=index, theta=theta.tolist(), potential=float(state.potential_energy),
                    energy=float(state.energy), diverging=bool(state.diverging), steps=int(state.num_steps),
                    acceptance=float(state.accept_prob), step_size=float(state.adapt_state.step_size),
                    evaluations=evaluations))
    report(dict(event="complete", counts={s.name: int(counts[s]) for s in LogProbStatus},
                evaluations=evaluations))
