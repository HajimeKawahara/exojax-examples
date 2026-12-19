"""Compare NUTS across a moving convective boundary to scalar quadrature."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import quad

from exojax.atm.rce_device import ColumnEvaluation
from exojax.atm.rce_device_implicit import (
    DerivativeStatus, make_device_implicit_rce_solver, make_rce_log_prob,
)
from nuts import run_chain


def crossing():
    """A continuous prediction with a known derivative jump at zero."""
    neutral = 300. * 4.**.25

    def column(t, bottom, p):
        flux = jnp.array([t[0]/300., bottom/neutral - .1*p[0]])
        excess = jnp.array([jnp.log(bottom/t[0])/jnp.log(4.) - .25])
        return ColumnEvaluation(flux, excess, True, 0)

    solve = make_device_implicit_rce_solver([1.], [.5, 4.], [300.], neutral, 1., column,
        flux_atol=1.e-10, flux_rtol=0., stability_atol=1.e-10, invalid_derivative="zero")

    def observation(state):
        return 10 * (state.bottom_temperature/neutral - 1 + .6*state.convective_flux[1])

    density = make_rce_log_prob(solve, lambda state, p: -.5*((observation(state)+.13)/.35)**2,
                                prior_valid=lambda p: abs(p[0]) <= 1.)
    sample = jax.jit(solve)
    at_switch = sample(jnp.array([0.]))
    assert at_switch.state.converged and not at_switch.derivative_valid
    assert at_switch.derivative_status == DerivativeStatus.CONVECTIVE_SWITCH
    for p, scale in ((-.5, 1.), (.5, .6)):
        state = sample(jnp.array([p]))
        assert state.derivative_valid and bool(state.state.convective_mask[0]) == (p > 0)
        np.testing.assert_allclose(observation(state.state), scale*p, atol=1.e-8)
        score = jax.grad(lambda x: density(x)[0])(jnp.array([p]))
        np.testing.assert_allclose(score[0], -(scale*p+.13)*scale/.35**2, atol=1.e-8)

    # Radiative solutions have bottom/neutral = 1 + .1 p and zero convection.
    # Convective solutions pin the bottom and carry .1 p in convective flux.
    def weight(x):
        predicted = min(x, 0.) + .6*max(x, 0.)
        return np.exp(-.5*((predicted + .13)/.35)**2)

    norm = quad(weight, -1., 1., points=[0.])[0]
    probability = quad(weight, 0., 1.)[0] / norm
    mean = quad(lambda x: x*weight(x), -1., 1., points=[0.])[0] / norm
    events = []
    run_chain(density, [-1.], [1.], [-.3], seed=275, warmup=200, draws=3000, report=events.append)
    retained = [r for r in events if r["event"] == "draw"]
    x = np.array([r["theta"][0] for r in retained])
    return dict(transitions=int(np.count_nonzero(np.diff(x > 0))),
                quadrature_mean=mean, sample_mean=float(x.mean()), quadrature_active=probability,
                sample_active=float(np.mean(x > 0)), divergences=sum(r["diverging"] for r in retained),
                counts=events[-1]["counts"])


def test_moving_convective_boundary(isolated_test_environment):
    result = crossing()
    assert result["divergences"] == 0 and result["transitions"] > 200
    assert abs(result["quadrature_mean"] - result["sample_mean"]) < .05
    assert abs(result["quadrature_active"] - result["sample_active"]) < .05
