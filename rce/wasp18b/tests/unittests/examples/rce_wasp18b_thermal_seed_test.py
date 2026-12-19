"""Require native acceptance after thermal initialization at unchanged parameters."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exojax.atm.rce_device import ColumnEvaluation, make_device_rce_solver


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "continuation"))
    return importlib.import_module("_rce_wasp18b_p8_thermal")


def setup(convection=False):
    def evaluate(t, tb, p):
        if convection:
            flux = jnp.array([100. + t[0] - (2000. + p[0]), 100. + .02 * (tb - 5000.)])
            excess = jnp.atleast_1d((tb - 3000.) / 3000.)
        else:
            flux = jnp.array([100. + t[0] - (2100. + p[0]) + .02 * (tb - 3500.),
                              100. + .02 * (tb - 3500.)])
            excess = jnp.array([-1.])
        return ColumnEvaluation(flux, excess, jnp.array(True), jnp.int32(0))

    def valid(t, tb, p):
        values = jnp.append(t, tb)
        return jnp.all(jnp.isfinite(values) & (values >= 1500.) & (values <= 4500.))

    initial = (jnp.array([2000.]), jnp.array(2500.), jnp.array([False]))
    c = evaluate(initial[0], initial[1], jnp.array([0.]))
    state = SimpleNamespace(temperature=initial[0], bottom_temperature=initial[1],
        convective_mask=initial[2], converged=False, domain_valid=True, physics_valid=True,
        scaled_residual=(c.net_flux - 100.) / .1, stability_residual=c.stability_excess)
    column = SimpleNamespace(nodes=np.array([2000., 2500.]), temperature_range=(1500., 4500.),
        solver_options=dict(flux_atol=.1, flux_rtol=0., stability_atol=1e-8),
        internal_flux=100., evaluate=evaluate, temperature_valid=valid)
    context = SimpleNamespace(bind=lambda f, column: jax.jit(f))
    return column, context, state


@pytest.mark.parametrize("convection", [False, True])
def test_thermal_candidate_requires_and_passes_native_acceptance(module, convection):
    column, context, state = setup(convection)
    thermal = module.PreparedThermalSeed(column, context)
    record = {}
    candidate = thermal.run(jnp.array([0.]), state, record, lambda: None)
    assert candidate.fixed_mask_root != convection
    assert candidate.stop_reason == ("convection_required" if convection else "fixed_mask_root")
    assert bool(candidate.initial_state[2][0]) == convection
    if convection:
        assert record["accepted"][-1]["max_scaled_residual"] > 1.
    native = make_device_rce_solver([1.], [.1, 10.], [2000.], 2500., 100., column.evaluate,
        valid_temperature=column.temperature_valid, **column.solver_options)
    root = native(jnp.array([0.]), candidate.initial_state)
    assert root.converged and int(root.status) == 0
    assert np.max(np.abs(root.flux_residual)) <= .1
    assert np.max(root.stability_residual) <= 1e-8
    assert np.min(root.convective_flux) >= -.1


def test_budget_does_not_mark_an_unfinished_seed_as_a_root(module):
    column, context, state = setup()
    candidate = module.PreparedThermalSeed(column, context).run([0.], state, {}, lambda: None,
                                                               max_evaluations=1)
    assert not candidate.fixed_mask_root and candidate.evaluations == 1
    np.testing.assert_allclose(candidate.initial_state[0], state.temperature)
    np.testing.assert_allclose(candidate.initial_state[1], state.bottom_temperature)


def test_a_state_from_different_parameters_is_rejected(module):
    column, context, state = setup()
    with pytest.raises(ValueError, match="does not match these parameters"):
        module.PreparedThermalSeed(column, context).run([100.], state, {}, lambda: None)


@pytest.mark.parametrize("change", [dict(convective_mask=jnp.array([True])),
    dict(stability_residual=jnp.array([1.])), dict(physics_valid=False),
    dict(scaled_residual=jnp.array([np.nan, 0.]))])
def test_active_unstable_or_invalid_states_are_not_relaxed_as_radiative(module, change):
    column, context, state = setup()
    state.__dict__.update(change)
    with pytest.raises(ValueError, match="stable radiative failure"):
        module.PreparedThermalSeed(column, context).run([0.], state, {}, lambda: None)
