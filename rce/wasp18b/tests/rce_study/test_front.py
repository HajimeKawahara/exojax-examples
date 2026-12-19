"""Diagnostics must solve, preserve the front, and keep failures."""

import numpy as np
import pytest

import front
from branch import active_step


def test_transport_fixed_points_and_uniform_grid():
    i = np.arange(161)
    n = len(i)
    p = np.exp(i*.004)
    edges = np.eye(n)
    matrix = np.vstack((edges, np.diff(edges, axis=0)))
    left = (np.where(i < 77, 3000., 2100.), matrix)
    right = (np.where(i < 84, 3001., 2090.), matrix*2)
    for index, reference in [(77, left), (84, right)]:
        t, jac = front.interpolate(p, left, right, index)
        np.testing.assert_allclose(t, reference[0])
        np.testing.assert_allclose(jac, reference[1])
    t, jac = front.interpolate(p, left, right, 78)
    assert 1+np.argmin(np.diff(t)) == 78
    np.testing.assert_array_equal(jac[n:] != 0, matrix[n:] != 0)
    assert t[78] == pytest.approx(2100. - 10./np.sqrt(7))
    p[100] *= 1.0001
    with pytest.raises(ValueError, match="uniform"):
        front.interpolate(p, left, right, 78)


def test_correct_requires_fresh_balances_and_rejects_another_front():
    trial = np.array([3000., 2100., 2099.])
    root = trial + [2., 1., -1.]
    jac = np.vstack((np.eye(3), np.zeros((2, 3))))
    records = []

    def evaluate(x):
        return np.r_[x-np.log(root), -1., -1.]

    args = (trial, jac, np.zeros(2, bool))
    accept = lambda x, q, mask: np.max(abs(q[:3])) < 1.e-12
    t, mask = front.correct(*args, 1, evaluate, active_step, accept, records.append)
    np.testing.assert_allclose(t, root)
    assert not mask.any() and [r["converged"] for r in records] == [False, True]
    with pytest.raises(ValueError, match="budget"):
        front.correct(*args, 1, evaluate, active_step, lambda *a: False, records.append, budget=3)
    with pytest.raises(ValueError, match="left"):
        front.correct(*args, 2, evaluate, active_step, accept, records.append)
