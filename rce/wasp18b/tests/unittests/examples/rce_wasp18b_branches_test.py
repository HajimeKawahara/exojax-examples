"""Distinguish a harmless constant RORR tie from a branch-splitting tie."""

import importlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.fixture
def margins(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "examples"))
    return importlib.import_module("_rce_wasp18b_branches").rorr_directional_margins


def test_structural_and_splitting_ties(margins):
    depth = jnp.ones((2, 1, 2, 1))
    weights = jnp.array([.4, .6])
    structural = jax.jit(margins)(depth, depth * .2, weights)
    assert structural["near_ties"] == 3
    assert structural["splitting_near_ties"] == 0
    assert np.isinf(structural["minimum_linear_crossing_step"])
    tangent = jnp.zeros_like(depth).at[1, 0, 1, 0].set(1.)
    split = jax.jit(margins)(depth, tangent, weights)
    assert split["splitting_near_ties"] > 0
    assert split["minimum_linear_crossing_step"] == 0


def test_known_crossing_margin(margins):
    depth = jnp.array([[[[1.], [3.]]], [[[0.], [1.]]]])
    tangent = jnp.zeros_like(depth).at[1, 0, 1, 0].set(1.)
    result = margins(depth, tangent, jnp.array([.5, .5]))
    assert result["near_ties"] == result["splitting_near_ties"] == 0
    np.testing.assert_allclose(result["minimum_linear_crossing_step"], 1.)
