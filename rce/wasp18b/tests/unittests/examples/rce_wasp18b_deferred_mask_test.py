"""Check mask timing without weakening convergence or failure handling."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from exojax.atm.rce_device import ColumnEvaluation, DeviceRceResult, RceStatus


@pytest.fixture
def prepared(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "examples"))
    cls = importlib.import_module("_rce_wasp18b_deferred_mask").DeferredMaskContinuation
    solver = cls.__new__(cls)
    solver.max_stages = 4
    solver.convective_support = False
    solver.initial_state = (jnp.array([2000.]), jnp.array(2500.), jnp.array([False]))
    solver.column = SimpleNamespace(internal_flux=100.)
    solver.solver_options = dict(flux_atol=.1, flux_rtol=0., stability_atol=1e-8)
    return solver


def returned(initial, status, *, excess=1., iterations=1, shift=1., net=99.):
    t, tb, mask = initial
    return DeviceRceResult(t + shift, tb + shift, jnp.array([100., net]),
        jnp.array([0., 0.]), mask, jnp.array([0., 0.]), jnp.array([excess]),
        jnp.array([0., 0.]), jnp.int32(iterations), jnp.int32(1), jnp.int32(0),
        jnp.array(True), jnp.array(True), jnp.int32(0), jnp.array(status == RceStatus.CONVERGED),
        jnp.int32(status))


@pytest.mark.parametrize("status,expected", [
    (RceStatus.MAX_ITERATIONS, [False, False]),
    (RceStatus.DOMAIN_STEP_FAILED, [False, True]),
    (RceStatus.LINE_SEARCH_FAILED, [False, True]),
    (RceStatus.MAX_ACTIVE_SET_ITERATIONS, [False, True]),
])
def test_only_iteration_limits_defer_the_mask(prepared, status, expected):
    calls, stages = [], []
    original = prepared.initial_state

    def solve(p, initial):
        calls.append(bool(initial[2][0]))
        return returned(initial, status if len(calls) == 1 else RceStatus.CONVERGED)

    prepared.solve = solve
    result = prepared.run([0.], on_stage=stages.append)
    assert calls == expected
    assert result.state.converged and result.stop_reason == "converged"
    assert stages[0].get("mask_update_deferred", False) == (status == RceStatus.MAX_ITERATIONS)
    assert stages[0]["next_convective_mask"] == expected[1:]
    assert [s["index"] for s in stages] == [0, 1]
    assert prepared.initial_state is original and prepared.max_stages == 4


def test_a_budget_limit_is_still_a_failure(prepared):
    prepared.max_stages = 2
    prepared.solve = lambda p, seed: returned(seed, RceStatus.MAX_ITERATIONS)
    result = prepared.run([0.])
    assert not result.state.converged and result.stop_reason == "stage_budget_exhausted"
    assert len(result.stages) == 2
    assert all(s["initial_convective_mask"] == [False] for s in result.stages)


def test_unchanged_failure_and_callback_interruption_restore_the_caller(prepared):
    original = prepared.initial_state
    prepared.solve = lambda p, seed: returned(seed, RceStatus.LINE_SEARCH_FAILED,
                                              excess=-1., iterations=0, shift=0.)
    result = prepared.run([0.])
    assert result.stop_reason == "unchanged_failed_state" and not result.state.converged

    def interrupt(stage):
        raise TimeoutError("Checkpoint")

    with pytest.raises(TimeoutError):
        prepared.run([0.], interrupt)
    assert prepared.initial_state is original and prepared.max_stages == 4


def test_cycles_across_native_stages_still_stop(prepared):
    prepared.solve = lambda p, seed: returned(seed, RceStatus.DOMAIN_STEP_FAILED,
                                              iterations=0, shift=0., net=101.)
    result = prepared.run([0.])
    assert result.stop_reason == "repeated_failed_state" and not result.state.converged
    assert [s["initial_convective_mask"] for s in result.stages] == [[False], [True]]
    np.testing.assert_array_equal(prepared.initial_state[2], [False])


def test_real_native_solver_can_still_reach_convection_after_a_domain_failure(prepared):
    def evaluate(t, tb, p):
        return ColumnEvaluation(jnp.array([100. + t[0] - (2000. + p[0]),
                                           100. + .02 * (tb - 5000.)]),
                                jnp.atleast_1d((tb - 3000.) / 3000.),
                                jnp.array(True), jnp.int32(0))

    def valid(t, tb, p):
        values = jnp.append(t, tb)
        return jnp.all((values >= 1500.) & (values <= 4500.))

    column = SimpleNamespace(solver_arguments=([1.], [.1, 10.], [2000.], 2500., 100., evaluate),
        solver_options=dict(flux_atol=.1, flux_rtol=0., stability_atol=1e-8),
        temperature_valid=valid, internal_flux=100.)
    solver = type(prepared)(column, jnp.array([0.]), max_stages=6)
    first = solver.run(jnp.array([0.]))
    other = solver.run(jnp.array([20.]))
    repeated = solver.run(jnp.array([0.]))
    for result in (first, other, repeated):
        assert result.state.converged and result.stop_reason == "converged"
        assert bool(result.state.convective_mask[0])
        assert np.max(np.abs(result.state.flux_residual)) <= .1
        np.testing.assert_allclose(result.state.bottom_temperature, 3000., atol=1e-6)
        assert result.stages[0]["initial_temperature_K"] == [2000.]
    np.testing.assert_allclose(other.state.temperature, [2020.], atol=1e-6)
    np.testing.assert_array_equal(first.state.temperature, repeated.state.temperature)
