"""Local gas-equilibrium retries for the WASP-18b preflight."""

import jax
import jax.numpy as jnp


def with_retries(profile, equilibrium, initial, bounds):
    """Keep successful cold rows and retry stalled rows at the requested T and P.

    Only an in-domain, converged neighbor can initialize a retry. The guesses
    are independent of sampler history and carry no derivative. The same
    convergence and conservation tests apply to the solution at the target.
    """
    def evaluate(setup, T, P, b, *, Pref, options, return_diagnostics):
        if not return_diagnostics or options.method != "vmap_cold":
            raise ValueError("The retry protocol requires independent rows with diagnostics")
        kw = dict(Pref=Pref, options=options, return_diagnostics=True)
        cold = profile(setup, T, P, b, **kw)

        def row(inputs):
            t, p, previous = inputs

            def attempt(state, offset):
                candidate = t + offset

                def warm(_):
                    guess, info = equilibrium(
                        setup, jax.lax.stop_gradient(candidate), p,
                        jax.lax.stop_gradient(b), **kw)

                    def resolve(_):
                        init = initial(jax.lax.stop_gradient(guess.ln_n),
                                       jax.lax.stop_gradient(jnp.log(guess.ntot)))
                        return equilibrium(setup, t, p, b, init=init, **kw)

                    return jax.lax.cond(info["converged"], resolve, lambda _: state, None)

                allowed = ((candidate >= bounds[0]) & (candidate <= bounds[1])
                           & ~state[1]["converged"])
                return jax.lax.cond(allowed, warm, lambda _: state, None), None

            def retry(_):
                return jax.lax.scan(attempt, previous, jnp.array([1., -1., .25, -.25]))[0]

            return jax.lax.cond(previous[1]["converged"], lambda _: previous, retry, None)

        return jax.lax.cond(jnp.all(cold[1]["converged"]), lambda _: cold,
                            lambda _: jax.lax.map(row, (T, P, cold)), None)

    return evaluate
