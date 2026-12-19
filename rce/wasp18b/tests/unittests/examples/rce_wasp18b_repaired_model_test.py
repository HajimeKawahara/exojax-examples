"""Preserve direct successes and require native acceptance of recovery seeds."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from exojax.atm.rce_device import RceStatus


@pytest.fixture
def module(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    for path in (root / "continuation", root / "examples", Path(__file__).resolve().parent):
        monkeypatch.syspath_prepend(str(path))
    return importlib.import_module("_rce_wasp18b_p8_repaired_model")


def stage(status, *, mask=False, residual=2., temperature=2000.):
    from rce_wasp18b_deferred_mask_test import returned
    from rce_wasp18b_validation import serializable

    initial = (jnp.array([temperature]), jnp.array(2500.), jnp.array([mask]))
    state = returned(initial, status, shift=0.)._replace(scaled_residual=jnp.array([residual, residual]))
    return dict(index=0, status_name=RceStatus(status).name, state=serializable(state._asdict())), state


def model(module, native_states):
    result = module.PreparedThermalPreflightModel.__new__(module.PreparedThermalPreflightModel)
    original = (jnp.array([1234.]), jnp.array(2345.), jnp.array([False]))
    result.repair_solver = SimpleNamespace(initial_state=original)
    received = []

    def native(parameters, on_stage):
        saved, state = native_states.pop(0)
        on_stage(saved)
        return SimpleNamespace(state=state, stop_reason="native_result")

    def thermal(parameters, state, record, save):
        received.append(state)
        record["fixed_mask_root"] = True
        save()
        return SimpleNamespace(initial_state=(state.temperature, state.bottom_temperature, state.convective_mask))

    result.repair_solver.run = native
    result.thermal = SimpleNamespace(run=thermal)
    return result, received, original


def test_complementarity_failure_does_not_hide_the_earlier_stalled_mask(module):
    stalled, _ = stage(RceStatus.LINE_SEARCH_FAILED, mask=True, residual=1e6)
    small, _ = stage(RceStatus.MAX_ACTIVE_SET_ITERATIONS, residual=.1)
    attempt = dict(stages=[stalled, small])
    repaired, calls, original = model(module, [stage(RceStatus.CONVERGED, residual=0.)])
    state = repaired.repair_attempt([0.], attempt, lambda: None)
    assert state.converged and len(calls) == 1 and bool(calls[0].convective_mask[0])
    assert attempt["repairs"][0]["source_state"] == stalled["state"]
    assert repaired.repair_solver.initial_state is original


def test_a_thermal_candidate_is_not_a_prediction_when_native_still_fails(module):
    failed = stage(RceStatus.LINE_SEARCH_FAILED)
    repaired, calls, original = model(module, [failed, failed])
    attempt = dict(stages=[failed[0]])
    assert repaired.repair_attempt([0.], attempt, lambda: None) is None
    assert len(calls) == 1 and attempt["repair_stop_reason"] == "repeated_failed_seed"
    assert repaired.repair_solver.initial_state is original


def test_native_mask_extension_requires_no_thermal_search(module):
    fixed, _ = stage(RceStatus.MAX_ACTIVE_SET_ITERATIONS, residual=.1)
    repaired, calls, _ = model(module, [stage(RceStatus.CONVERGED, residual=0.)])
    assert repaired.repair_attempt([0.], dict(stages=[fixed]), lambda: None).converged
    assert not calls


def test_interruption_restores_the_repair_solver_seed(module):
    failed, _ = stage(RceStatus.LINE_SEARCH_FAILED)
    repaired, _, original = model(module, [])

    def stop():
        raise TimeoutError("Checkpoint")

    with pytest.raises(TimeoutError):
        repaired.repair_attempt([0.], dict(stages=[failed]), stop)
    assert repaired.repair_solver.initial_state is original


def test_successful_original_policy_is_preserved(module, monkeypatch):
    _, expected = stage(RceStatus.CONVERGED, residual=0.)
    monkeypatch.setattr(module.PreparedPreflightModel, "solve", lambda *args: expected)
    repaired, calls, _ = model(module, [])
    assert repaired.solve([0.], {}, lambda: None) is expected
    assert not calls


def test_recovery_waits_for_both_original_seeds_to_fail(module, monkeypatch):
    attempted = []
    first, _ = stage(RceStatus.LINE_SEARCH_FAILED)
    _, expected = stage(RceStatus.CONVERGED, residual=0.)

    def direct(self, p, record, save):
        record["attempts"] = [dict(seed_case="a", stages=[first]), dict(seed_case="b", stages=[first])]
        raise FloatingPointError("Both original seeds failed")

    def repair(self, p, attempt, save):
        attempted.append(attempt["seed_case"])
        return expected if attempt["seed_case"] == "b" else None

    monkeypatch.setattr(module.PreparedPreflightModel, "solve", direct)
    monkeypatch.setattr(module.PreparedThermalPreflightModel, "repair_attempt", repair)
    repaired, _, _ = model(module, [])
    record = {}
    assert repaired.solve([0.], record, lambda: None) is expected
    assert attempted == ["a", "b"] and record["repair_seed_case"] == "b"
    assert record["state"]["converged"]
