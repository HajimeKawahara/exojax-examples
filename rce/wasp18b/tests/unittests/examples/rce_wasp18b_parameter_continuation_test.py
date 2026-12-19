"""Check the root-only transport contract of parameter continuation."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def follow(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "examples"))
    return importlib.import_module("_rce_wasp18b_parameter_continuation").follow_parameter_path


def state(p, valid=True):
    return SimpleNamespace(temperature=np.array([2000. + p]), bottom_temperature=2500.,
        convective_mask=np.array([False]), converged=valid, status=0 if valid else 2,
        domain_valid=True, physics_valid=True)


class LocalSolver:
    """A basin-limited solver whose failed return would poison a later seed."""

    def __init__(self):
        self.initial_state = (np.array([1234.]), 2345., np.array([True]))
        self.calls = []

    def run(self, parameters, on_stage):
        seed = float(self.initial_state[0][0] - 2000.)
        target = float(parameters[0])
        self.calls.append((seed, target))
        valid = abs(target - seed) <= .3
        result = state(target if valid else 999., valid)
        on_stage(result)
        return SimpleNamespace(state=result)


def callbacks(**overrides):
    return dict(accept=lambda state, p: True, on_start=lambda *args: None,
                on_stage=lambda *args: None, on_step=lambda *args: None, **overrides)


def test_bisection_carries_only_roots_and_restores_original_seed(follow):
    solver = LocalSolver()
    original = solver.initial_state
    result = follow(solver, [0.], state(0.), [1.], **callbacks())
    assert result.reached and result.stop_reason == "converged"
    np.testing.assert_array_equal(result.parameters, [1.])
    np.testing.assert_allclose(result.state.temperature, [2001.])
    assert any(abs(target - seed) > .3 for seed, target in solver.calls)
    assert all(seed != 999. for seed, target in solver.calls)
    assert solver.initial_state is original
    previous = list(solver.calls)
    solver.calls.clear()
    repeated = follow(solver, [0.], state(0.), [1.], **callbacks())
    assert repeated.reached and solver.calls == previous


def test_a_failed_independent_audit_cannot_advance_the_path(follow):
    solver = LocalSolver()
    audit_calls = []

    def audit(s, p):
        audit_calls.append(float(p[0]))
        return len(audit_calls) > 1

    opts = callbacks()
    opts["accept"] = audit
    result = follow(solver, [0.], state(0.), [1.], **opts)
    assert result.reached and audit_calls[0] == .25
    assert solver.calls[:2] == [(0., .25), (0., .125)]


def test_budget_exhaustion_does_not_return_a_midpoint_as_target(follow):
    solver = LocalSolver()
    result = follow(solver, [0.], state(0.), [1.], max_attempts=1, **callbacks())
    assert result.state.converged
    assert not result.reached and result.stop_reason == "attempt_budget_exhausted"
    np.testing.assert_array_equal(result.parameters, [.25])


def test_minimum_step_retains_failure_without_claiming_a_target(follow):
    solver = LocalSolver()
    opts = callbacks()
    opts["accept"] = lambda *args: False
    result = follow(solver, [0.], state(0.), [1.], minimum_step=.125, **opts)
    assert not result.reached and result.stop_reason == "minimum_step"
    assert solver.calls == [(0., .25), (0., .125)]


def test_interruption_restores_seed(follow):
    solver = LocalSolver()
    original = solver.initial_state

    def interrupt(*args):
        raise TimeoutError("Checkpoint")

    opts = callbacks()
    opts["on_stage"] = interrupt
    with pytest.raises(TimeoutError):
        follow(solver, [0.], state(0.), [1.], **opts)
    assert solver.initial_state is original


def test_failed_anchor_is_rejected_before_physics(follow):
    solver = LocalSolver()
    with pytest.raises(ValueError, match="converged anchor"):
        follow(solver, [0.], state(0., False), [1.], **callbacks())
    assert not solver.calls


@pytest.mark.parametrize("options", [dict(initial_step=0), dict(minimum_step=.5),
    dict(max_attempts=0), dict(max_attempts=True)])
def test_invalid_budgets_are_rejected(follow, options):
    with pytest.raises(ValueError):
        follow(LocalSolver(), [0.], state(0.), [1.], **callbacks(), **options)
