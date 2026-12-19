"""An opacity window must preserve the original primal and tangent."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exojax.opacity.diffgrid.core import cross_section_matrix, interpolate_log_cross_section
from line_window import covers, expand, intervals, select


GRID = np.arange(1., 6.)/8192.
T = 1./np.array([1.25, 4.1, 2.27])*8192.
INDEX = np.array([0, 3, 1])


def test_every_layer_and_every_profile_must_match():
    k = intervals(GRID, T)
    np.testing.assert_array_equal(k, INDEX)
    assert covers(GRID, k, [T, T*1.01])
    for x in (np.nan, np.inf, -1., 0., 1./GRID[2], 1./GRID[3], 1./GRID[0]):
        assert not covers(GRID, k, [T, [T[0], T[1], x]])
    assert not covers(GRID, k, [[T[0]]])
    assert not covers(GRID, k, [])


def test_knots_and_rounding_do_not_enter_the_fast_path():
    for i, knot in enumerate(GRID):
        t = 1./knot
        k = intervals(GRID, [t])
        assert k[0] == min(i, len(GRID)-2)
        for value in (t, np.nextafter(t, np.inf), np.nextafter(t, 0.)):
            assert not covers(GRID, k, [[value]])


@pytest.mark.parametrize("grid,temperature", [
    (GRID[::-1], T), ([1., 1.], T), ([np.nan], [0.]), (GRID, T*10.), (GRID, [-2.])])
def test_wrong_coordinates(grid, temperature):
    with pytest.raises(ValueError):
        intervals(grid, temperature)


def test_values_derivatives_and_floor_on_unsorted_layers():
    with jax.experimental.enable_x64():
        rng = np.random.default_rng(20261215)
        grid = jnp.asarray(GRID)
        values = jnp.array(rng.normal(-50., 3., (len(T), len(grid), 37)))
        slopes = jnp.array(rng.normal(0., 1.e5, values.shape))
        floor = -51.
        clipped = (grid, select(values, INDEX), select(slopes, INDEX), floor)
        full = (grid, values, slopes, floor)
        sparse = expand(clipped, INDEX)
        for t in (T, T*1.01):
            for operator, length in ((interpolate_log_cross_section, 3), (cross_section_matrix, 4)):
                def apply(table):
                    return jax.jvp(lambda x: operator(x, *table[:length]), (jnp.array(t),),
                                   (jnp.array([.2, .3, -.4]),))
                expected = apply(full)
                assert np.isfinite(expected).all()
                np.testing.assert_array_equal(apply(sparse), expected)
        assert np.isnan(cross_section_matrix(T[::-1], *sparse)).any()
        with pytest.raises(ValueError):
            expand(full, INDEX)
