"""Compare tie bounds with all admissible orders in a small RORR problem."""

from itertools import permutations, product

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exojax.opacity.ckd.mixing import mix_ckd_rorr
from tie_response import envelope, implicit


def alternatives(levels, changes):
    """Exact integration on 16 equiprobable subintervals with weights 1/4 and 3/4."""
    states = [(levels[0], changes[0])]
    for b, db in zip(levels[1:], changes[1:], strict=True):
        following = []
        for a, da in states:
            values = (a[:, None]+b).ravel()
            tangent = (da[:, :, None]+db[:, None, :]).reshape(len(da), -1)
            sizes = np.array([1, 3, 3, 9])
            for order in permutations(range(4)):
                order = list(order)
                if np.any(np.diff(values[order]) < 0):
                    continue
                rows = np.repeat(np.vstack((values, tangent))[:, order], sizes[order], axis=1)
                rebinned = np.column_stack((rows[:, :4].mean(axis=1), rows[:, 4:].mean(axis=1)))
                following.append((rebinned[0], rebinned[1:]))
        states = following
    return states


@pytest.mark.parametrize("constant", [False, True])
def test_encloses_every_order(isolated_test_environment, constant):
    levels = np.array([[1., 2.], [0., 1.], [1., 1.]])
    if constant:
        levels[:] = 0.
    changes = np.arange(18., dtype=float).reshape(3, 3, 2)**2
    weights = jnp.array([.25, .75])
    mix, radius, counts = jax.jit(envelope)(jnp.array(levels), jnp.array(changes), weights)

    def run(x):
        return mix_ckd_rorr(x[:, None, :, None], weights)[0, :, 0]

    actual, push = jax.linearize(run, jnp.array(levels))
    directions = jax.vmap(push, in_axes=1)(jnp.array(changes))
    np.testing.assert_array_equal(mix, actual)
    assert counts[0] >= counts[1] > 0
    for value, slopes in alternatives(levels, changes):
        np.testing.assert_allclose(value, actual, rtol=1.e-14)
        assert np.all(abs(slopes-directions) <= radius+1.e-10)


def test_ties_with_identical_slopes(isolated_test_environment):
    levels = jnp.ones((2, 2))
    slopes = jnp.ones((2, 1, 2))
    _, radius, counts = envelope(levels, slopes, jnp.ones(2))
    np.testing.assert_array_equal(radius, 0.)
    np.testing.assert_array_equal(counts, [3, 0])
    assert np.isnan(envelope(-levels, slopes, jnp.ones(2))[1]).all()
    with pytest.raises(ValueError):
        envelope(levels, slopes, jnp.ones(3))


def test_every_sign_in_implicit_system():
    a = np.array([[1., 2.], [3., -4.]])
    b = np.array([[1.], [4.]])
    x = np.linalg.solve(a, -b)
    e = .01*np.ones((2, 3))
    rho, defect, radius = implicit(a, b, x, e)
    assert 0 < rho < 1.
    for signs in product((-1, 1), repeat=e.size):
        delta = e*np.array(signs).reshape(e.shape)
        u, v = a+delta[:, :2], b+delta[:, 2:]
        assert np.all(abs(u@x+v) <= defect+1.e-14)
        assert np.all(abs(np.linalg.solve(u, -v)-x) <= radius+1.e-14)
    for changed in (-e, e[:, :2], e*1000., e*np.nan):
        with pytest.raises(ValueError):
            implicit(a, b, x, changed)
