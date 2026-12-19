"""Check the native RCE response under an outer explicit opacity binding."""

import inspect

import jax
import jax.numpy as jnp

from exojax.atm import rce_device_implicit as implicit


def control_solver(column, positions, temperatures):
    """Restrict the native derivative to the measured parameter/profile pairs."""
    def matches(u, bottom, p):
        valid_p = jnp.all(p == positions, axis=1)
        valid_t = jnp.max(abs(jnp.append(u, bottom) - temperatures), axis=1) < 1.e-9
        return valid_t & valid_p

    options = dict(column.solver_options, max_iterations=1, max_active_set_iterations=1)
    native = implicit.make_device_implicit_rce_solver(
        *column.solver_arguments, valid_temperature=column.temperature_valid,
        local_smoothness=lambda *args: jnp.any(matches(*args)), invalid_derivative="zero", **options)
    # The outer CKD binding supplies the jit boundary. A nested jit would
    # capture its table tracers across the custom JVP on JAX 0.6.2.
    solve = inspect.unwrap(native)
    if solve is native:
        raise ValueError("Missing native JIT wrapper")
    return solve, matches, native.invalid_derivative


def linearize_controls(column, refs):
    """Compile actual nonlinear physics, the native solve and both AD actions."""
    solve, _, _ = control_solver(column, jnp.asarray([r["p"] for r in refs]),
                                 jnp.asarray([r["t"] for r in refs]))

    def evaluate(parameters, t, mask, weights):
        def profile(p):
            result = solve(p, (t[:-1], t[-1], mask))
            state = result.state
            return jnp.append(state.temperature, state.bottom_temperature), result

        _, push, result = jax.linearize(profile, parameters, has_aux=True)
        direct = jax.vmap(push)(jnp.eye(parameters.size)).T
        reverse = jax.linear_transpose(push, parameters)(weights)[0]
        return result, direct, reverse
    return evaluate
