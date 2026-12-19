"""Continuation across a singular temperature matrix on a known curve."""

import numpy as np
import pytest

from branch import active_step
from turn import correct, partner


def test_fold_keeps_the_equilibrium_at_the_prescribed_temperature():
    def evaluate(x, p):
        return np.array([x[0]-x[1], -x[1]**2 - p[-1] - .01, -1.])

    def accept(x, q, mask):
        return (abs(q[:2]) < 1.e-12).all() and not mask[0]

    x = np.zeros(2)
    p = np.zeros(3)
    seed = (x, evaluate(x, p), p, np.array([False]))
    jac = np.array([[1., -1.], [0., 0.], [0., 0.]])
    forcing = np.array([0., -1., 0.])
    path = []
    inputs = (active_step, evaluate, accept, path.append)
    points = [correct(seed, p, jac, forcing, 1, np.exp(t), *inputs) for t in (-.12, 0., .1)]
    np.testing.assert_allclose([s[2][-1] for s in points], [-.0244, -.01, -.02])
    start, target, new = partner(points, jac, forcing, 1)
    other = correct(start, target, new, forcing, 1, None, *inputs)
    np.testing.assert_allclose(other[0], [-.1, -.1], atol=1.e-10)
    np.testing.assert_array_equal(other[2], points[2][2])
    np.testing.assert_array_equal(p, np.zeros(3))
    assert np.linalg.matrix_rank(jac) == 1
    assert sum(r["converged"] for r in path) == 4
    with pytest.raises(ValueError, match="maximum"):
        partner(points[:2] + points[1:2], jac, forcing, 1)
    with pytest.raises(ValueError, match="budget"):
        correct(seed, p, jac, forcing, 1, 1., active_step, evaluate,
                lambda *args: False, path.append, budget=2)
    assert not path[-1]["converged"]
