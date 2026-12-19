"""Exercise the optional sampler without the private physical archive."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import truncnorm

from exojax.atm.rce_device_implicit import LogProbStatus, RceLogProbDiagnostics
from likelihood import log_likelihood
import nuts
from physical_nuts import NeedEvaluation, trajectory


pytestmark = pytest.mark.usefixtures("isolated_test_environment")
OK = RceLogProbDiagnostics(0, 0, 0)


def test_box_prior_and_jacobian():
    lo, hi = np.array([-3., 1.]), np.array([2., 3.])
    z = jnp.array([.2, -2.])
    _, log_density = nuts.box(z, lo, hi)
    jac = jax.jacfwd(lambda v: nuts.box(v, lo, hi)[0])(z)
    np.testing.assert_allclose(log_density, np.linalg.slogdet(jac)[1] - np.log(hi-lo).sum())
    assert np.isfinite(nuts.box(jnp.array([-1000., 1000.]), lo, hi)[1])
    with pytest.raises(ValueError, match="bounds"):
        nuts.transformed(lambda _: (0., OK), hi, lo)


def test_normal_moments_and_trial_counts():
    history = []

    def normal(theta):
        return -.5 * jnp.sum(((theta-.25)/.6)**2), OK

    nuts.run_chain(normal, [-.4], [1.5], [0.], seed=132, warmup=150, draws=1500,
                   report=history.append)
    initial, *samples, complete = history
    assert initial["event"] == "initial" and initial["evaluations"] == 1
    assert complete["event"] == "complete"
    assert 1 + sum(h["steps"] for h in samples) == complete["counts"]["ACCEPTED"]
    draws = np.array([h["theta"] for h in samples if h["event"] == "draw"])
    assert len(draws) == 1500
    expected = truncnorm((-.4-.25)/.6, (1.5-.25)/.6, loc=.25, scale=.6)
    np.testing.assert_allclose([draws.mean(), draws.std()], [expected.mean(), expected.std()], atol=.06)


@pytest.mark.parametrize("warmup", [0, 3])
def test_bad_unretained_proposal_invalidates_chain(warmup):
    history = []

    def diagnostic(theta):
        at_start = theta[0] == 0.
        status = jnp.where(at_start, 0, int(LogProbStatus.DERIVATIVE_INVALID))
        return -theta[0]**2, RceLogProbDiagnostics(status, 0, jnp.where(at_start, 0, 2))

    with pytest.raises(RuntimeError, match="Discard"):
        nuts.run_chain(diagnostic, [-1.], [1.], [0.], seed=12, warmup=warmup, draws=1,
                       report=history.append, max_depth=2)
    assert [r["event"] for r in history] == ["initial", "invalid"]
    assert history[-1]["failures"][0]["status"] == "DERIVATIVE_INVALID"


def test_invalid_gradient_despite_finite_likelihood():
    history = []
    with pytest.raises(RuntimeError, match="Discard"):
        nuts.run_chain(lambda t: (jnp.sqrt(t[0]), OK), [-1.], [1.], [0.],
                       seed=0, warmup=0, draws=1, report=history.append)
    assert history[0]["failures"][0]["finite"] is False


def test_host_replay_uses_actual_requested_values_and_total_jacobian():
    matrix = np.array([[1., -.2], [.1, 1.]])
    obs, sigma = np.array([.7, .9]), np.array([.3, .4])
    lo, hi, initial = np.zeros(2), np.ones(2), np.array([.3, .5])
    settings = dict(seed=13, warmup=0, draws=1, max_depth=2, step_size=.15)

    def full(p):
        return matrix @ p**2, 2*matrix*p

    def run(provider):
        return trajectory(provider, obs, sigma, lo, hi, initial, **settings)

    result = run(full)
    assert result["status"] == "complete"
    bank = {}

    def partial(p):
        if p.tobytes() not in bank:
            raise NeedEvaluation(p)
        return bank[p.tobytes()]

    for position in result["visited"]:
        paused = run(partial)
        assert paused["status"] == "pending" and paused["requested"] == position
        point = np.array(position)
        bank[point.tobytes()] = full(point)
    assert run(partial) == result
    events = []

    def analytic(theta):
        return log_likelihood(matrix @ theta**2, obs, sigma), OK

    nuts.run_chain(analytic, lo, hi, initial, report=events.append, **settings)
    assert events[-1] == result["events"][-1]
    for k in ("theta", "potential", "energy", "acceptance"):
        np.testing.assert_allclose(events[1][k], result["events"][1][k], atol=1.e-12, rtol=1.e-12)
    with pytest.raises(ValueError, match="response"):
        run(lambda p: (p, np.full((2, 2), np.nan)))


def test_forward_and_reverse_synthetic_tree():
    from verlet import check

    lower = np.array([-1., .2, np.log(.1)])
    upper = np.array([1., 1.2, 0.])
    truth = np.array([.5, .2182862883383252, np.log(.12)])
    sigma = np.array([.01, .1, .1])
    settings = dict(seed=20261215, warmup=0, draws=1, step_size=.001, max_depth=2,
                    inverse_mass=np.diag([.04, 1., 16.]))
    values = []

    def provider(t):
        values.append((t**2, np.diag(2.*t)))
        return values[-1]

    result = trajectory(provider, truth**2, sigma, lower, upper, truth, **settings)
    points = np.array(result["visited"])
    y, jac = map(np.stack, zip(*values))
    args = (sigma, lower, upper, settings, result["events"])
    for n in range(1, 4):
        replay = check(points[:n], y[:n], jac[:n], *args, pending=points[n])
        assert replay["retained"] is None
    replay = check(points, y, jac, *args)
    assert replay["reverse_error"] < 1.e-12
    jac[1] *= -1.
    with pytest.raises(ValueError, match="Verlet"):
        check(points, y, jac, *args)
