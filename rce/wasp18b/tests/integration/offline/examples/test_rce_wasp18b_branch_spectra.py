"""Batch branch spectra preserve transfer, seam selection, and total derivatives."""

from copy import copy
import importlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.integration.offline.examples.test_rce_wasp18b_streaming import fixture_manifest, modules


def test_batch_matches_independent_full_transfer_and_gradients(modules, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4] / "results"))
    helper = importlib.import_module("_rce_wasp18b_p8_branch_spectra")
    manifest, column, constant = fixture_manifest(modules, tmp_path)
    metadata, plan = modules.stream.load_streaming_opacities(manifest)
    names = column.chemistry.species

    class Chemistry:
        species = names

        def __call__(self, temperature, metal, carbon):
            return constant._replace(x=constant.x.at[:, 0].multiply(jnp.exp(metal)*carbon/.6))

    column.chemistry = Chemistry()
    streamed = copy(column)
    streamed.lbl, streamed.resolved_stream = metadata, plan
    nodes = jnp.array([[2300., 2700., 3000.], [1800., 2900., 3300.], [2310., 2690., 3015.]])
    parameters = jnp.array([[0., .6, -.7], [.1, .5, -.5], [.01, .601, -.69]])
    responses = jnp.array([[[10., 20., 30.], [20., -15., 50.], [5., 10., 80.]],
                           [[-15., 12., 23.], [15., -3., 6.], [13., 45., -9.]]])
    seen = []
    prediction, derivative, diagnostics = helper.branch_spectra(
        streamed, nodes, parameters, responses, [0, 1], on_chunk=lambda i, n: seen.append((i, n)))

    def full(t, p):
        chemistry = column.chemistry(t, p[0], p[1])
        return column.spectrum(t[:-1], t[-1], p, chemistry, resolving_power=700.)

    for index in range(3):
        np.testing.assert_allclose(prediction[index], full(nodes[index], parameters[index]),
                                   rtol=2e-12, atol=1e-15)
    for index in range(2):
        p = parameters[index]

        def expected(value):
            return full(nodes[index] + responses[index] @ (value-p), value)

        np.testing.assert_allclose(derivative[index], jax.jacfwd(expected)(p), rtol=2e-10, atol=1e-15)
        sigma, observed = np.full(3, 1e-5), np.array([.001, .002, .003])
        actual = helper.gaussian_statistics(prediction[index], observed, sigma, derivative[index])
        loglike = lambda v: -.5*jnp.sum(((observed-expected(v))/sigma)**2 + jnp.log(2*jnp.pi*sigma**2))
        np.testing.assert_allclose(actual["log_likelihood"], loglike(p), rtol=2e-12)
        np.testing.assert_allclose(actual["log_likelihood_gradient"], jax.grad(loglike)(p), rtol=2e-10)
        for axis in range(3):
            step = jnp.eye(3)[axis]*1e-4
            fd = (expected(p+step) - expected(p-step))/(2e-4)
            np.testing.assert_allclose(derivative[index, :, axis], fd, rtol=1e-6, atol=1e-12)
    assert seen == [(1, 2), (2, 2)]
    assert diagnostics["all_chunk_coefficients_verified"]
    assert diagnostics["splitting_clip_counts"] == [[0, 0, 0], [0, 0, 0]]
    assert plan._column is None and plan._calculate is None
    with pytest.raises(ValueError, match="positive uncertainties"):
        helper.gaussian_statistics(prediction[0], observed, np.zeros(3))
    with pytest.raises(ValueError, match="unique anchor"):
        helper.branch_spectra(streamed, nodes, parameters, responses, [0, 0])
