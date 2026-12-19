"""Check continuous temperature initialization and explicit-mask isolation."""

import importlib
from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "examples"))
    return importlib.import_module("_rce_wasp18b_temperature_seed")


@pytest.fixture
def bank():
    coordinates = np.array(list(product([-1., 0., 1.], [.2, .6, 1.2], [-2., -1., 0.])))
    matrix = np.array([[.1, .02], [.05, -.02], [.1, .06]])
    temperatures = np.exp(np.log([2000., 3000.]) + coordinates @ matrix)
    return coordinates, temperatures, matrix


def test_interpolation_reproduces_grid_and_affine_log_temperature(module, bank):
    coordinates, temperatures, matrix = bank
    seed = module.InterpolatedTemperatureSeed(coordinates, temperatures)
    for p, t in zip(coordinates, temperatures):
        np.testing.assert_allclose(seed(p), t, rtol=1e-14)
    p = np.array([.3, .47, -1.3])
    np.testing.assert_allclose(seed(p), np.exp(np.log([2000., 3000.]) + p @ matrix), rtol=1e-14)
    assert np.all(seed(p) >= temperatures.min(axis=0))
    assert np.all(seed(p) <= temperatures.max(axis=0))


def test_seed_is_continuous_at_the_original_nearest_seed_face(module, bank):
    coordinates, temperatures, _ = bank
    seed = module.InterpolatedTemperatureSeed(coordinates, temperatures)
    center = np.array([.5, .3, -1.7])
    differences = [np.max(np.abs(seed(center + [h, 0, 0]) - seed(center - [h, 0, 0])))
                   for h in (1e-4, 1e-5)]
    assert differences[1] < .11 * differences[0]


@pytest.mark.parametrize("p", [[1.001, .6, -1.], [0., np.nan, -1.], [0., .6]])
def test_no_extrapolation_or_invalid_parameter_values(module, bank, p):
    seed = module.InterpolatedTemperatureSeed(*bank[:2])
    with pytest.raises(ValueError):
        seed(p)


@pytest.mark.parametrize("kind", ["missing", "duplicate", "negative"])
def test_invalid_root_banks_are_rejected(module, bank, kind):
    coordinates, temperatures, _ = bank
    if kind == "missing":
        coordinates, temperatures = coordinates[:-1], temperatures[:-1]
    elif kind == "duplicate":
        coordinates[-1] = coordinates[0]
    else:
        temperatures[0, 0] = -1.
    with pytest.raises(ValueError):
        module.InterpolatedTemperatureSeed(coordinates, temperatures)


def test_wrapper_keeps_explicit_mask_and_restores_seed_on_interrupt(module, bank):
    seed = module.InterpolatedTemperatureSeed(*bank[:2])
    received = []

    class Base:
        def run(self, p, on_stage):
            received.append(self.initial_state)
            on_stage(None)
            return self.initial_state

    wrapped = module.with_interpolated_temperature(Base, seed)()
    original = (np.array([1234.]), 2345., np.array([True]))
    wrapped.initial_state = original
    p = np.array([.3, .47, -1.3])
    result = wrapped.run(p, lambda stage: None)
    np.testing.assert_allclose(np.r_[result[0], result[1]], seed(p), rtol=1e-6)
    assert result[2] is original[2] and wrapped.initial_state is original

    def interrupt(stage):
        raise TimeoutError("Checkpoint")

    with pytest.raises(TimeoutError):
        wrapped.run(p, interrupt)
    assert wrapped.initial_state is original and len(received) == 2
