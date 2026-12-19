"""Test the same traced opacity and point restriction with and without a score."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exojax.atm.rce_device import ColumnEvaluation
from exojax.atm.rce_device_implicit import DerivativeStatus, LogProbStatus
from guarded_controls import control_actions
from implicit_controls import linearize_controls


@pytest.mark.parametrize("guarded", [False, True], ids=["profile", "profile_and_score"])
def test_control_actions(isolated_test_environment, guarded):
    refs = [dict(p=np.array([.6]), t=np.array([1500., 1600., 1800.]),
                 value=-4., partials=[1., 2., 3., -1.])]
    data = SimpleNamespace(scale=None)
    t = refs[0]["t"]

    def evaluate(u, b, p):
        flux = 100. + (jnp.append(u, b) - t) * data.scale - (p[0]-.6)
        return ColumnEvaluation(flux, -jnp.ones_like(u), jnp.asarray(True), jnp.int32(0))

    column = SimpleNamespace(
        solver_arguments=([1., 2.], [.5, 1.5, 2.5], t[:-1], t[-1], 100., evaluate),
        solver_options={}, temperature_valid=None)
    p = refs[0]["p"]
    if guarded:
        bounds = (p, np.array([.8]))
        with pytest.raises(ValueError):
            control_actions(column, refs+refs, *bounds)
        check = control_actions(column, refs, *bounds)
    else:
        check = linearize_controls(column, refs)

    @jax.jit
    def bound(scale, point):
        data.scale = scale
        try:
            result = check(point, t, jnp.zeros(2, bool), jnp.arange(3.))
            return result if guarded else (result, None)
        finally:
            data.scale = None

    for scale in (1., 3., 1.5):
        (r, jac, pull), score = bound(scale, p)
        assert r.derivative_valid and data.scale is None
        np.testing.assert_allclose(pull, [3./scale])
        np.testing.assert_allclose(jac, np.full((3, 1), 1./scale))
        if guarded:
            status, value, direct, reverse = score
            assert status.status == LogProbStatus.ACCEPTED
            np.testing.assert_allclose(value, -4., atol=1.e-9)
            np.testing.assert_allclose(direct, [6./scale-1.])
            np.testing.assert_allclose(reverse, direct)

    for target, code in [(np.inf, LogProbStatus.DERIVATIVE_INVALID), (-np.inf, LogProbStatus.PRIOR_EXCLUDED)]:
        (r, jac, pull), score = bound(1., np.nextafter(p, target))
        assert r.state.converged and not r.derivative_valid
        assert r.derivative_status == DerivativeStatus.NONSMOOTH_PHYSICS
        assert not np.any(jac) and not np.any(pull)
        if guarded:
            status, value, direct, reverse = score
            assert status.status == code and np.isneginf(value)
            assert not np.any(direct) and not np.any(reverse)
