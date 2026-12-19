"""Require native acceptance after thermally adjusting a diagnosed mask change."""

import importlib
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exojax.atm.rce_device import ColumnEvaluation, RceStatus


@pytest.fixture
def module(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    for path in (root / "continuation", root / "examples"):
        monkeypatch.syspath_prepend(str(path))
    return importlib.import_module("_rce_wasp18b_p8_transition_model")


def column():
    def evaluate(t, tb, p):
        return ColumnEvaluation(jnp.array([t[0] - 2000., tb - 2300.]),
            jnp.atleast_1d((tb - 2400.) / 2400.), jnp.array(True), jnp.int32(0))

    def valid(t, tb, p):
        nodes = jnp.r_[t, tb]
        return jnp.all(jnp.isfinite(nodes) & (nodes >= 1500.) & (nodes <= 4500.))

    return SimpleNamespace(internal_flux=0., evaluate=evaluate, temperature_valid=valid,
        temperature_range=(1500., 4500.), solver_arguments=([1.], [.1, 10.], [2000.], 2400., 0., evaluate),
        solver_options=dict(flux_atol=.1, flux_rtol=0., stability_atol=1e-8,
                            convective_mask_initial=np.array([True])))


def failed_stage():
    from _rce_wasp18b_continuation import PreparedMaskContinuation
    from rce_wasp18b_validation import serializable
    c = column()
    solver = PreparedMaskContinuation(c, jnp.array([0.]), max_stages=1)
    result = solver.run([0.])
    assert int(result.state.status) == RceStatus.MAX_ACTIVE_SET_ITERATIONS
    return c, serializable(result.stages[0])


def test_mask_change_recomputes_residual_and_never_claims_a_root(module):
    c, stage = failed_stage()
    state = module.transition_seed(stage, c)
    assert not state.converged and not bool(state.convective_mask[0])
    assert np.max(np.abs(stage["state"]["scaled_residual"])) <= 1.
    assert np.max(np.abs(state.scaled_residual)) > 1.
    np.testing.assert_allclose(state.convective_flux, 0.)
    np.testing.assert_allclose(state.flux_residual, state.radiative_flux)
    np.testing.assert_array_equal(state.temperature, stage["state"]["temperature"])


def test_a_fabricated_mask_transition_is_rejected(module):
    c, stage = failed_stage()
    stage["next_convective_mask"] = [True]
    with pytest.raises(ValueError, match="native complementarity"):
        module.transition_seed(stage, c)


def test_invalid_or_unfinished_states_do_not_trigger_a_transition(module):
    c, stage = failed_stage()
    for changes in (dict(domain_valid=False), dict(physics_valid=False),
                    dict(scaled_residual=[2., 0.]), dict(status=int(RceStatus.MAX_ITERATIONS))):
        changed = deepcopy(stage)
        changed["state"].update(changes)
        assert module.transition_seed(changed, c) is None


def test_thermal_mask_transition_reaches_a_valid_native_equilibrium(module):
    from _rce_wasp18b_deferred_mask import DeferredMaskContinuation
    from _rce_wasp18b_p8_thermal import PreparedThermalSeed

    c, stage = failed_stage()
    model = module.PreparedTransitionPreflightModel.__new__(module.PreparedTransitionPreflightModel)
    model.column = c
    model.thermal = PreparedThermalSeed(c, SimpleNamespace(bind=lambda f, column: jax.jit(f)), constrained=True)
    model.repair_solver = DeferredMaskContinuation(c, jnp.array([0.]), max_stages=6)
    original = model.repair_solver.initial_state
    attempt = dict(stages=[stage])
    state = model.repair_attempt([0.], attempt, lambda: None)
    assert bool(state.converged) and int(state.status) == 0
    assert not bool(state.convective_mask[0])
    assert np.max(np.abs(state.flux_residual)) <= .1
    assert np.max(state.stability_residual) <= 1e-8
    assert np.min(state.convective_flux) >= -.1
    assert attempt["repairs"][0]["kind"] == "mask_transition_thermal"
    assert model.repair_solver.initial_state is original
    check = importlib.import_module("analyze_rce_wasp18b_p8_repaired_seeds").check_transition
    check(attempt["repairs"][0], [stage], c.solver_options, c.internal_flux)
    altered = deepcopy(attempt["repairs"][0])
    altered["source_state"]["scaled_residual"][1] = 0.
    with pytest.raises(ValueError, match="diagnostics changed"):
        check(altered, [stage], c.solver_options, c.internal_flux)
