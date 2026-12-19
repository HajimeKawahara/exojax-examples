"""Entropy preparation is separate from radiative flux acceptance."""

import numpy as np
import pytest

from isentrope import project, target


def test_merging_and_massless_bottom():
    s = np.array([8., 4., 6., 7., 10.])
    c = np.array([1., 2., 1., 2.])
    goal = target(s, np.array([False, True, False, False]), c)
    np.testing.assert_allclose(goal, [8., 5.6, 5.6, 5.6, 5.6])
    assert abs((goal[:-1]-s[:-1]) @ c) < 1.e-12
    s[-1] = 3.
    assert target(s, np.array([False, True, False, False]), c)[-1] == 3.
    assert target(s, np.array([False, True, False, True]), c)[-1] == goal[-1]


def test_nonlinear_entropy_iterations_and_heat_capacity_guard():
    t = np.array([8., 5., 6., 4.])
    args = (t, np.array([False, True, False]), np.ones(3), np.ones(3))
    z, s, mask, path = project(*args, lambda t: (t**2, 2*t**2))
    assert len(path) > 2 and path[0]["error"] == 11. and path[-1]["error"] <= 1.e-8
    np.testing.assert_array_equal(mask, args[1])
    np.testing.assert_allclose(z**2, s)
    with pytest.raises(ValueError, match="heat capacity"):
        project(*args, lambda t: (t, -t))
    with pytest.raises(ValueError, match="did not converge"):
        project(*args, lambda t: (t**2, 2*t**2), iterations=1)
