"""Small controls for the branch corrector and energy diagnostic."""

from types import SimpleNamespace

import numpy as np
import pytest

import branch
import continuation
import limiter
import response
import thermal


def test_switch_and_order_independent_nonlinear_return():
    a = SimpleNamespace(x=np.zeros(2), t=np.ones(2), mask=np.array([False]),
        p=np.array([-.2]), q=np.array([0., 0., -.2]), forcing=np.array([[0.], [0.], [1.]]),
        jac=np.array([[1., 0.], [0., 1.], [0., 1.]]))

    def evaluate(x, p):
        return np.array([x[0], x[1], x[1] + p[0] + .05*x[1]**2])

    def accept(x, q, mask):
        return max(q[1:]) <= 1.e-10 and abs(max(q[1:])) <= 1.e-10 and min(q[1:]) < -1.e-8

    def path(p, bound=1.):
        return list(branch.correction_path(a, np.array([p]), evaluate, accept, bound))

    convective = path(.2)
    assert len(convective) > 1 and convective[-1]["mask"] == [True]
    assert convective[-1]["q"][1] < 0. and abs(convective[-1]["q"][2]) < 1.e-10
    assert path(-.1)[-1]["mask"] == [False]
    assert path(.2) == convective
    with pytest.raises(ValueError, match="budget"):
        path(0.)
    with pytest.raises(ValueError, match="guard"):
        path(.2, .01)
    with pytest.raises(ValueError, match="Cycling"):
        branch.active_step(np.array([0., 0., 1.]), a.jac * [[1.], [1.], [-1.]], a.mask)


def test_minmod_bracket_and_exact_tie():
    pressure = np.exp(np.arange(4))
    x, v = np.array([0., 1., 3., 7.]), np.array([0., 0., -1., -2.])
    root, cells = limiter.first_change(pressure, x, v)
    assert np.isclose(root, 1.) and cells == [1]
    for h, expected in ((.99, [1, 1]), (1.01, [2, 1]), (2.01, [0, 0])):
        np.testing.assert_array_equal(limiter.choices(limiter.slopes(pressure, x + h*v)), expected)
    with pytest.raises(ValueError, match="boundary"):
        limiter.first_change(pressure, np.array([0., 1., 1., 3.]), v)


def test_continuation_never_reuses_a_rejected_seed():
    def anchor(p):
        x = np.array([p, 0.])
        return SimpleNamespace(t=np.exp(x), x=x, p=np.array([p]), q=np.array([0., 0., -1.]),
            saved={"temperature_range_K": [.5, 3.]}, branch="trial", mask=np.array([False]),
            jac=np.array([[1., 0.], [0., 1.], [0., 1.]]), forcing=np.array([[-1.], [0.], [0.]]))

    def certify(previous, p, x, mask):
        np.testing.assert_allclose(x, [p[0], 0.])
        return None if p[0] - previous.p[0] > .21 else anchor(p[0])

    events = []
    result = continuation.trace(anchor(0.), [.8], 1., certify, events.append)
    assert result.p[0] == .8 and events[0]["reason"] == "temperature_step"
    assert any(s.get("reason") == "correction_failed" for s in events)
    here = 0.
    for s in events:
        assert s["start"] == here
        if s["certified"]:
            here = s["stop"]
    assert here == 1.
    with pytest.raises(ValueError, match="refinement"):
        continuation.trace(anchor(0.), [.8], 1., lambda *args: None, events.append, halvings=3)
    with pytest.raises(ValueError, match="endpoint"):
        continuation.trace(anchor(0.), [.8], 1., lambda *args: anchor(0.), events.append)


def test_energy_conservation_and_constrained_decay():
    t, mass = np.array([1., 1., 2., 1.]), np.array([1., 2., 1.])
    group, radiative = np.array([0, 0, 1]), np.array([3., 1., 6., 4.])
    ds, convective = thermal.energy(t, mass, group, radiative)
    np.testing.assert_allclose(ds, [1.e-4, -1.e-4])
    np.testing.assert_allclose(convective, [0., 3., 0., 0.], atol=1.e-14)
    np.testing.assert_allclose(np.diff(radiative+convective), 1.e4*mass*t[:-1]*ds[group])
    system = SimpleNamespace(operator=np.array([[-1., 3.], [0., -2.]]), group_index=group,
                             log_temperature_basis=np.eye(2)[[0, 0, 1, 1]])
    summary, metric, vectors = thermal.modes(system, t, np.array([True, False, False]))
    assert summary["dynamic_modes"] == 2 and summary["slowest_rate_per_s"] == -1.
    for v in vectors.values():
        assert v @ metric @ v > 0 and v @ metric @ system.operator @ v < 0
    system.operator[0, 0] = 1.
    with pytest.raises(ValueError, match="decaying"):
        thermal.modes(system, t, np.array([True, False, False]))


def test_recycled_joint_actions_recover_a_fresh_dense_solve():
    rng = np.random.default_rng(72)
    n = 31
    t = rng.uniform(1800., 3100., n)
    scale = np.geomspace(.01, 1.e6, n)[:, None]
    reference = scale * (np.eye(n) + .05*rng.normal(size=(n, n)))
    actual = reference + scale * .02*rng.normal(size=(n, 3)) @ rng.normal(size=(3, n))
    forcing = scale * rng.normal(size=(n, 3))
    visited = {}

    def joint(dx, axis):
        visited[axis] = dx
        return actual @ dx + forcing[:, axis]

    result, checks = response.implicit(t, reference, forcing, joint)
    assert len(checks) > 3 and sum(r["passed"] for r in checks) == 3
    np.testing.assert_allclose(result, np.linalg.solve(actual, -forcing), rtol=1.e-10, atol=1.e-10)
    for j in range(3):
        np.testing.assert_array_equal(result[:, j], visited[j])
    with pytest.raises(ValueError, match="budget"):
        response.implicit(t, reference, forcing, joint, budget=1)
    with pytest.raises(ValueError, match="Invalid joint JVP"):
        response.implicit(t, reference, forcing, lambda v, j: v * np.nan)
    with pytest.raises(ValueError, match="Stagnant"):
        response.implicit(t, reference, forcing, lambda v, j: forcing[:, j])
