"""Check external two-solution NUTS against an analytic independent score."""

import numpy as np
import pytest
from scipy.special import expit

from paired_nuts import trajectory
from physical_nuts import NeedEvaluation, trajectory as single_trajectory
from trajectory_audit import check


def test_replay_two_solutions(isolated_test_environment):
    left, right = np.array([-1., -.5]), np.array([1., 2.])
    theta = np.array([.14, .32])
    y, s = np.array([.82, .11]), np.array([.13, .25])
    slope = np.array([1.45, -1.25])
    pre = np.array([.66, .09])
    plan = dict(warmup=1, draws=2, max_depth=3, step_size=.05, target_accept=.85, inverse_mass=np.eye(2))
    bank = {}

    def odds(t):
        return .6 + t@slope

    def lookup(t):
        if tuple(t) not in bank:
            raise NeedEvaluation(t)
        return bank[tuple(t)]

    def run():
        return trajectory(lookup, odds, y, s, left, right, theta, seed=26, **plan)

    for _ in range(24):
        result = run()
        if result["status"] == "complete":
            break
        p = np.array(result["requested"])
        assert tuple(p) not in bank
        jacobian = np.array([[[.5, -.2], [.6, .1]], [[.2, .7], [1.2, -.1]]])
        bank[tuple(p)] = pre + jacobian@p, jacobian
    assert result["status"] == "complete" and len(bank) > 3
    assert result == run()

    def likelihood(p, f, jac):
        weight = expit(odds(p))
        r = (y-f)/s
        L = np.exp(-.5*np.sum(r**2, axis=1))/np.prod(np.sqrt(2*np.pi)*s)
        terms = np.array([1-weight, weight])*L
        total = terms.sum()
        grad = np.einsum("b,bi,bij->j", terms, r/s, jac)/total
        return np.log(total), grad+(terms[1]/total-weight)*slope

    setup = dict(plan, lower=left, upper=right, observed=y, sigma=s, seeds=[26], starts=[theta])
    trees = check(setup, 0, result, bank, likelihood=likelihood)
    assert max(row["reverse_error"] for row in trees) < 1.e-10
    with pytest.raises(ValueError):
        check(setup, 0, result, bank, likelihood=lambda p, f, j: (likelihood(p, f, j)[0], np.zeros(2)))


def test_odds_and_both_solutions_are_required(isolated_test_environment):
    y = np.ones(2)
    settings = dict(warmup=0, draws=1, seed=5)
    args = (y, y, -y, y, np.zeros(2))
    with pytest.raises(ValueError, match="odds"):
        trajectory(None, None, *args, **settings)
    for f in (np.ones((1, 2)), np.array([[1., 1.], [np.nan, 1.]])):
        with pytest.raises(ValueError, match="Incomplete pair"):
            trajectory(lambda t: (f, np.ones((2, 2, 2))), lambda t: 1., *args, **settings)


def test_only_single_branch_can_request_a_rounded_endpoint(isolated_test_environment):
    args = ([0.], [1.], [0.], [1.], [.5])
    # A large step forces the sigmoid to round to a face of the box.
    settings = dict(warmup=0, draws=1, seed=5, max_depth=1, step_size=1.e3)

    def single(point):
        if point[0] != .5:
            raise NeedEvaluation(point)
        return [0.], [[0.]]

    def pair(point):
        f, j = single(point)
        return [f, f], [j, j]

    run = single_trajectory(single, *args, **settings)
    assert run["status"] == "pending" and run["requested"] in ([0.], [1.])
    with pytest.raises(ValueError, match="open box"):
        trajectory(pair, lambda _: 0., *args, **settings)
