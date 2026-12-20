"""Compare the P8 cell contributions with the isothermal formal solution."""

import importlib
from dataclasses import replace
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from tests.integration.offline.examples.test_rce_wasp18b_streaming import fixture_manifest, modules


def test_emission_budget(modules, tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(root / "results"))
    emission = importlib.import_module("_rce_wasp18b_emission")
    _, column, gas = fixture_manifest(modules, tmp_path)
    column.settings = replace(column.settings, stellar_scattering=True)
    monkeypatch.setattr(modules.column, "absorption_fluxes", emission.absorption_fluxes)
    temperature = jnp.full_like(column.pressure, 2500.)
    full, reflected, cells, parts, combined, depth = emission.emission_budget(
        column, temperature, 2500., jnp.array([0., .6, -.7]), gas, column.resolved_opacity_tables(),
    )
    # With a constant Planck function each layer emits the loss of transmission.
    tau = np.cumsum(depth, axis=0)
    transmission = sum(2 * mu * weight * np.exp(-tau / mu)
                       for mu, weight in zip(column.mus, column.angular_weights))
    source = modules.column.piBarr(temperature[:1], column.nu)[0]
    expected = -np.diff(transmission, axis=0, prepend=1., append=0.) * source
    np.testing.assert_allclose(cells, expected, atol=1e-10, rtol=1e-11)
    np.testing.assert_allclose(full - reflected, source, rtol=1e-12)
    assert np.all(reflected > 0)
    np.testing.assert_allclose(combined, depth, rtol=1e-12)
    assert len(parts) == 5 and np.all(parts > 0)
    np.testing.assert_allclose(parts.sum(0) + cells[-1] + reflected, full, rtol=1e-12)
