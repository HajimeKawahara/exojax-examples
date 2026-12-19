"""One-sided RORR derivatives at a real rebinning kink and away from ties."""

import importlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exojax.opacity.ckd.mixing import mix_ckd_rorr


@pytest.mark.parametrize("tied", [False, True])
def test_rorr_sides_match_one_sided_differences(monkeypatch, tied):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "continuation"))
    sides = importlib.import_module("check_rce_wasp18b_p8_rorr").rorr_sides
    depth = jnp.array([[[[1.], [3.]]], [[[0.], [2. if tied else 1.]]]])
    tangent = jnp.zeros_like(depth).at[1, 0, 1, 0].set(1.)
    weights = jnp.array([.4, .6])
    value, right, left = jax.jit(sides)(depth, tangent, weights)
    np.testing.assert_array_equal(value, mix_ckd_rorr(depth, weights))
    h = 1e-4
    np.testing.assert_allclose(right, (mix_ckd_rorr(depth+h*tangent, weights)-value)/h, atol=1e-10)
    np.testing.assert_allclose(left, (value-mix_ckd_rorr(depth-h*tangent, weights))/h, atol=1e-10)
    if tied:
        assert np.max(np.abs(right-left)) > .1
    else:
        np.testing.assert_allclose(right, left)
        expected = jax.jvp(lambda x: mix_ckd_rorr(x, weights), (depth,), (tangent,))[1]
        np.testing.assert_allclose(right, expected)
