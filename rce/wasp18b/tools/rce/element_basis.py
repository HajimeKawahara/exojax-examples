"""Center the gas chemical potentials along conserved element rows."""

from dataclasses import replace

import jax
import jax.numpy as jnp


def residual(matrix, amounts, b, potentials):
    """Evaluate the weighted stationarity and inventory residual at the returned n.

    The element multipliers are free. Equilibrate the columns of the weighted
    design before solving for them, including when a charge row is tiny.
    """
    design = matrix.T * amounts[:, None]
    unit = design / jnp.linalg.norm(design, axis=0)
    rhs = amounts * potentials
    dual = jnp.linalg.solve(unit.T @ unit, unit.T @ rhs)
    return jnp.linalg.norm(jnp.r_[rhs - unit @ dual, matrix @ amounts - b])


def with_centering(profile, equilibrium, initial, bounds):
    """Retry only failed finite rows, using the same T, P, b and tolerances.

    On A n = b, subtracting A.T c from h shifts the Gibbs objective by
    the constant -c.T b. The integer element offsets and log-amount guesses
    are numerical choices. Differentiate the converged equilibrium only.
    """
    def solve(setup, T, P, b, *, Pref, options, return_diagnostics):
        if not return_diagnostics or options.method != "vmap_cold":
            raise ValueError("Independent gas solves with diagnostics are required")
        kw = dict(Pref=Pref, options=options, return_diagnostics=True)
        cold = profile(setup, T, P, b, **kw)
        matrix = jnp.asarray(setup.formula_matrix, dtype=T.dtype)

        def row(inputs):
            t, p, previous = inputs
            original, info = previous
            amounts = jax.lax.stop_gradient(original.ln_n)
            total = jax.lax.stop_gradient(jnp.log(original.ntot))

            def retry(_):
                h = setup.hvector_func(t)
                g = h + amounts - total + jnp.log(p / Pref)
                dual = jnp.linalg.solve(matrix @ matrix.T, matrix @ g)
                shift = jax.lax.stop_gradient(matrix.T @ jnp.rint(dual))
                centered = replace(setup, hvector_func=lambda u: setup.hvector_func(u) - shift)
                state, diag = equilibrium(centered, t, p, b, init=initial(amounts, total), **kw)
                target = h + state.ln_n - jnp.log(state.ntot) + jnp.log(p / Pref)
                check = jax.lax.stop_gradient(residual(matrix, state.n, b, target - shift))
                err = jnp.maximum(check, diag["final_residual"])
                valid = diag["converged"] & jnp.isfinite(err) & (err <= options.epsilon_crit)
                return state, dict(diag, converged=valid, final_residual=err)

            allowed = (~info["converged"] & jnp.isfinite(total) & jnp.all(jnp.isfinite(amounts))
                       & (t >= bounds[0]) & (t <= bounds[1]))
            return jax.lax.cond(allowed, retry, lambda _: previous, None)

        return jax.lax.cond(jnp.all(cold[1]["converged"]), lambda _: cold,
                            lambda _: jax.lax.map(row, (T, P, cold)), None)

    return solve
