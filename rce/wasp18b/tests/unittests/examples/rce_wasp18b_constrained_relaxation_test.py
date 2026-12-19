"""Verify entropy elimination and native acceptance of constrained seeds."""

import importlib
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from exojax.atm.rce_device import _scaled_residual, make_device_rce_solver


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "continuation"))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent))
    return importlib.import_module("_rce_wasp18b_p8_constrained_relaxation")


def test_mixed_transform_retains_entropy_and_is_invertible(module):
    transform = module.mixed_heating_transform([True, False, True])
    original = np.array([5., 7., 3., 11.])
    np.testing.assert_array_equal(transform @ original, [2., 7., 3., 11.])
    np.testing.assert_allclose(np.linalg.solve(transform, transform @ original), original)


def test_damping_does_not_regularize_the_entropy_equation(module):
    matrix = np.array([[4., 1., -.2], [-2., -3., .4], [.1, -1., 2.]])
    residual = np.array([2., 5., -3.])
    step, _, _ = module.constrained_direction(matrix, residual, [1], .7)
    np.testing.assert_allclose(matrix[1] @ step + residual[1], 0., atol=1e-13)
    newton, _, _ = module.constrained_direction(matrix, residual, [1], 1e-12)
    np.testing.assert_allclose(newton, np.linalg.solve(matrix, -residual), rtol=1e-10)


def test_singular_entropy_equations_are_not_silently_dropped(module):
    with pytest.raises(np.linalg.LinAlgError):
        module.constrained_direction(np.diag([1., 0.]), np.array([1., 2.]), [1], 1.)


def test_constrained_seed_retains_active_mask_until_native_acceptance(module):
    # Reuse the actual radiation/entropy toy, not a mocked optimizer result.
    from rce_wasp18b_thermal_seed_test import setup
    from _rce_wasp18b_p8_thermal import PreparedThermalSeed

    column, context, state = setup(convection=True)
    state.temperature, state.bottom_temperature = jnp.array([2600.]), jnp.array(2700.)
    state.convective_mask = jnp.array([True])
    c = column.evaluate(state.temperature, state.bottom_temperature, jnp.array([0.]))
    state.scaled_residual = _scaled_residual(c, state.convective_mask, 100., .1, 1e-8)
    state.stability_residual = c.stability_excess
    record = {}
    candidate = PreparedThermalSeed(column, context, constrained=True).run([0.], state, record, lambda: None)
    assert candidate.fixed_mask_root and bool(candidate.initial_state[2][0])
    native = make_device_rce_solver([1.], [.1, 10.], [2000.], 2500., 100., column.evaluate,
        valid_temperature=column.temperature_valid, **column.solver_options)
    root = native(jnp.array([0.]), candidate.initial_state)
    assert root.converged and bool(root.convective_mask[0])
    np.testing.assert_allclose(root.bottom_temperature, 3000., atol=1e-6)
    np.testing.assert_allclose(root.convective_flux, [0., 40.], atol=1e-6)
