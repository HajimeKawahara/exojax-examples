"""Compose native RCE sensitivities with measured, point-specific scores."""

import inspect

import jax
import jax.numpy as jnp
import numpy as np

from exojax.atm import rce_device_implicit as implicit
from implicit_controls import control_solver


def control_actions(column, records, lower, upper):
    """Return joint state and density actions only at the supplied controls.

    Each score comes from the full resolved measurement at that state. Its
    affine extension only represents the value and first differential at
    the measurement. Reject all other parameters before using that score.
    """
    p0 = jnp.asarray([r["p"] for r in records])
    t0 = jnp.asarray([r["t"] for r in records])
    values = jnp.asarray([r["value"] for r in records])
    scores = jnp.asarray([r["partials"] for r in records])
    if (values.shape != (len(records),) or scores.shape != (len(records), t0.shape[1]+p0.shape[1])
            or len(np.unique(np.asarray(p0), axis=0)) != len(records)
            or not all(np.isfinite(x).all() for x in (p0, t0, scores, values))):
        raise ValueError("Invalid point-specific measurements")

    solve, matches, invalid_derivative = control_solver(column, p0, t0)

    def supported(state, p):
        return matches(state.temperature, state.bottom_temperature, p)

    def measured(state, p):
        i = jnp.argmax(supported(state, p))
        t = jnp.append(state.temperature, state.bottom_temperature)
        return values[i] + scores[i] @ jnp.append(t - t0[i], p - p0[i])

    def evaluate(point, t, mask, weights):
        def joint(p):
            result = solve(p, (t[:-1], t[-1], mask))

            # Share this one solve within the differentiated function so its
            # certificate and physical fields can be checked independently.
            def solved(_):
                return result

            solved.invalid_derivative = invalid_derivative
            guard = implicit.make_rce_log_prob(
                solved, measured, prior_valid=lambda x: jnp.all((x >= lower) & (x <= upper)),
                likelihood_valid=lambda state, x: jnp.any(supported(state, x)))
            value, diagnostics = inspect.unwrap(guard)(p)
            state = result.state
            profile = jnp.append(state.temperature, state.bottom_temperature)
            return jnp.append(profile, value), (result, diagnostics)

        values, push, (result, diagnostics) = jax.linearize(joint, point, has_aux=True)
        columns = jax.vmap(push)(jnp.eye(point.size)).T
        pull = jax.linear_transpose(push, point)
        reverse = pull(jnp.append(weights, 0.))[0]
        gradient = pull(jnp.append(jnp.zeros_like(weights), 1.))[0]
        return ((result, columns[:-1], reverse),
                (diagnostics, values[-1], columns[-1], gradient))

    return evaluate
