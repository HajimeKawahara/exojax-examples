"""Cold rows, in-domain restarts, original coordinates and their derivatives."""

from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from chemistry import with_retries
from element_basis import residual


class Gas(NamedTuple):
    ln_n: jax.Array
    ntot: jax.Array


def mock_solver(accept):
    def profile(setup, t, p, b, **kw):
        return Gas(-t, p), {"converged": p == 1}

    def equilibrium(setup, t, p, b, init=None, **kw):
        if init is None:
            return Gas(t, p), {"converged": (t >= 1) & (t <= 2)}
        # Make any accidental differentiation through the seed visible.
        return Gas(t*b + init[0], p), {"converged": jnp.asarray(accept)}

    return with_retries(profile, equilibrium, lambda *args: args, (1., 2.))


def test_chemistry_retries():
    opt = SimpleNamespace(method="vmap_cold")
    p = jnp.array([1., 2., 3.])
    t = jnp.array([1.5, 2., 1.])

    def f(temp, accept=True):
        return mock_solver(accept)(None, temp, p, 3., Pref=1., options=opt, return_diagnostics=True)

    state, info = jax.jit(f)(t)
    np.testing.assert_array_equal(info["converged"], True)
    np.testing.assert_allclose(state.ln_n, [-1.5, 7., 5.])
    np.testing.assert_array_equal(state.ntot, p)
    np.testing.assert_allclose(jax.grad(lambda x: f(x)[0].ln_n.sum())(t), [-1., 3., 3.])
    np.testing.assert_array_equal(f(t, False)[1]["converged"], [True, False, False])
    with pytest.raises(ValueError):
        mock_solver(True)(None, t, p, 3., Pref=1., options=opt, return_diagnostics=False)


def test_gibbs_residual_respects_element_gauge_and_detects_inventory_loss():
    a = jnp.array([[1., 0., 2.], [0., 1., 1.]])
    n = jnp.array([.75, .15, .05])
    b = a @ n
    g = jnp.array([1., 2., -.1])
    shift = a.T @ jnp.array([3., -5.])
    actual = residual(a, n, b, g)
    assert actual > .01
    np.testing.assert_allclose(residual(a, n, b, g+shift), actual, atol=2.e-6)
    assert residual(a, n, b, shift) < 2.e-6
    np.testing.assert_allclose(residual(a, n, b+.1, shift), np.sqrt(.02), atol=2.e-6)
