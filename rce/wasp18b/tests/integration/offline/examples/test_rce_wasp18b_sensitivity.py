"""Streamed total spectral responses agree across chunk seams with full AD."""

from copy import copy
import importlib

import jax
import jax.numpy as jnp
import numpy as np

from tests.integration.offline.examples.test_rce_wasp18b_streaming import fixture_manifest, modules


def test_streamed_sensitivity_matches_full_spectrum(modules, tmp_path):
    manifest, column, constant = fixture_manifest(modules, tmp_path)
    metadata, plan = modules.stream.load_streaming_opacities(manifest)
    names = column.chemistry.species

    class Chemistry:
        species = names

        def __call__(self, temperature, metal, carbon):
            x = constant.x.at[:, 0].multiply(jnp.exp(metal) * carbon / .6)
            return constant._replace(x=x)

    column.chemistry = Chemistry()
    streamed = copy(column)
    streamed.lbl, streamed.resolved_stream = metadata, plan
    nodes, p = jnp.array([2300., 2700., 3000.]), jnp.array([0., .6, -.7])
    response = jnp.array([[10., 20., 30.], [20., -15., 50.], [5., 10., 80.]])
    helper = importlib.import_module("_rce_wasp18b_sensitivity").make_streamed_response(streamed)
    predicted, jacobian, diagnostics = helper(nodes, p, response)

    def expected(parameters):
        t = nodes + response @ (parameters - p)
        chemistry = column.chemistry(t, parameters[0], parameters[1])
        return column.spectrum(t[:-1], t[-1], parameters, chemistry, resolving_power=700.)

    np.testing.assert_allclose(predicted, expected(p), rtol=2e-12, atol=1e-15)
    np.testing.assert_allclose(jacobian, jax.jacfwd(expected)(p), rtol=2e-10, atol=1e-15)
    for axis in range(3):
        h = jnp.eye(3)[axis] * 1e-4
        difference = (expected(p+h) - expected(p-h)) / (2e-4)
        np.testing.assert_allclose(jacobian[:, axis], difference, rtol=1e-6, atol=1e-12)
    assert diagnostics["all_chunk_coefficients_verified"]
    assert diagnostics["splitting_clip_counts"] == [0, 0, 0]
    assert plan._column is None and plan._calculate is None
