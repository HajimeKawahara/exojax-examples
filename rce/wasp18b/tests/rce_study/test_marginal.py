"""Coexisting radiative equilibria with analytically known branch likelihoods."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exojax.atm.rce_device import ColumnEvaluation
from exojax.atm.rce_device_implicit import (
    LogProbStatus, RceLogProbDiagnostics, make_device_implicit_rce_solver, make_rce_log_prob,
)
from likelihood import log_likelihood
from marginal import marginalize

DATA = np.array([.17, .26])
SIGMA = np.array([.47, 1.15])


def equilibria():
    """Two outer roots of one cubic flux law, with a separate unstable middle root."""
    def column(t, bottom, p):
        q = (bottom-330.)/30.-.25*p[0]
        flux = jnp.array([t[0]/300.-.04*p[0], 1.+.1*q*(q*q-1.)])
        excess = jnp.array([jnp.log(bottom/t[0])/jnp.log(4.)-.25])
        return ColumnEvaluation(flux, excess, True, 0)

    def branch(bottom):
        solve = make_device_implicit_rce_solver([1.], [.5, 4.], [300.], bottom, 1., column,
            flux_atol=1.e-11, flux_rtol=0., stability_atol=1.e-10, invalid_derivative="zero")

        def likelihood(state, _):
            f = jnp.array([(state.temperature[0]-300.)/12., (state.bottom_temperature-330.)/30.])
            return log_likelihood(f, DATA, SIGMA)

        return make_rce_log_prob(solve, likelihood, prior_valid=lambda p: abs(p[0]) <= 1.)

    a, b = branch(300.), branch(360.)
    return lambda p: marginalize(a(p), b(p), -.3+1.5*p[0])


def exact(x):
    odds = np.exp(-.3+1.5*x)
    low, high = [np.exp(-.5*np.sum(((np.array([x, sign+.25*x])-DATA)/SIGMA)**2))
                 / np.prod(np.sqrt(2.*np.pi)*SIGMA) for sign in (-1., 1.)]
    return (low+odds*high)/(1.+odds)


def test_two_returns_and_varying_odds(isolated_test_environment):
    likelihood = jax.jit(jax.value_and_grad(equilibria(), has_aux=True))
    for x in (-1., -.4, 0., .7, 1.):
        (ll, info), score = likelihood(jnp.array([x]))
        assert info.status == LogProbStatus.ACCEPTED
        np.testing.assert_allclose(ll, np.log(exact(x)), atol=1.e-8)
        expected = (np.log(exact(x+1.e-5))-np.log(exact(x-1.e-5)))/2.e-5
        np.testing.assert_allclose(score[0], expected, rtol=1.e-7, atol=1.e-8)


def test_never_drop_a_failed_branch(isolated_test_environment):
    ok = RceLogProbDiagnostics(0, 0, 0)
    for status in list(LogProbStatus)[1:]:
        failure = RceLogProbDiagnostics(status, 12, 4)
        for a, b in [((0., ok), (-jnp.inf, failure)), ((-jnp.inf, failure), (0., ok))]:
            ll, info = marginalize(a, b, 1000.)
            assert np.isnan(ll) and info == failure
    for odds in (-1000., 0., 1000.):
        assert float(marginalize((-4., ok), (-4., ok), odds)[0]) == pytest.approx(-4.)
    for bad in (np.inf, np.nan, -np.inf):
        assert marginalize((0., ok), (bad, ok), 0.)[1].status == LogProbStatus.NONFINITE_LOG_PROB
        assert marginalize((0., ok), (0., ok), bad)[1].status == LogProbStatus.NONFINITE_LOG_PROB
    with pytest.raises(ValueError, match="bins"):
        marginalize((jnp.ones(2), ok), (0., ok), 1.)
