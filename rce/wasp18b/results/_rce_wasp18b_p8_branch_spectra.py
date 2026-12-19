"""Evaluate local branch spectra together while reading each verified chunk once."""

from copy import copy

import jax
import jax.numpy as jnp
import numpy as np

from exojax.opacity.diffgrid.core import interpolate_log_cross_section


def branch_spectra(column, nodes, parameters, responses, anchor_indices, *, on_chunk=None):
    """Return all predictions and total Jacobians at the supplied anchors.

    The physical transfer, strict archive reader, duplicate seam policy, and
    global R=700 observation response are unchanged. Temperature responses
    must come from separately certified equilibrium derivatives.
    """
    nodes, parameters, responses = map(np.asarray, (nodes, parameters, responses))
    anchors = np.asarray(anchor_indices)
    if (nodes.ndim != 2 or parameters.shape != (nodes.shape[0], 3)
            or anchors.ndim != 1 or anchors.size == 0 or anchors.dtype.kind not in "iu"
            or np.any(anchors < 0) or np.any(anchors >= nodes.shape[0])
            or np.unique(anchors).size != anchors.size
            or responses.shape != (anchors.size, nodes.shape[1], 3)
            or not all(np.all(np.isfinite(a)) for a in (nodes, parameters, responses))
            or np.any(nodes <= 0)):
        raise ValueError("Require finite matching states, responses, and unique anchor indices")
    for t, p in zip(nodes, parameters):
        chemistry = column.chemistry(jnp.asarray(t), p[0], p[1])
        if (not bool(column.temperature_valid(t[:-1], t[-1], p))
                or not bool(jnp.all(chemistry.diagnostics.valid))):
            raise ValueError("Every spectral state must pass domain and chemistry checks")
    x = jnp.asarray(np.c_[np.log(nodes), parameters])
    directions = jnp.asarray(np.concatenate((responses / nodes[anchors, :, None],
                                             np.broadcast_to(np.eye(3), (anchors.size, 3, 3))), axis=1))

    @jax.jit
    def calculate(nu, stellar, tables, values, tangents):
        local = copy(column)
        local.nu, local.star_resolved = nu, stellar

        def spectrum(value):
            t, p = jnp.exp(value[:-3]), value[-3:]
            chemistry = column.chemistry(t, p[0], p[1])
            return local.fluxes(t[:-1], t[-1], p, chemistry,
                                resolved=True, resolved_tables=tables).upward[0]

        def derivative(pair):
            value, directions = pair
            _, linear = jax.linearize(spectrum, value)

            def clipping(direction):
                near_count, splitting_count = jnp.int32(0), jnp.int32(0)
                for inverse, grid, slope, floor in tables.values():
                    raw, tangent = jax.jvp(lambda u: interpolate_log_cross_section(
                        jnp.exp(u), inverse, grid, slope), (value[:-4],), (direction[:-4],))
                    ceiling = jnp.log(jnp.finfo(raw.dtype).max) - jnp.log(jnp.asarray(2., raw.dtype))
                    tolerance = 64*jnp.finfo(raw.dtype).eps*jnp.maximum(1., jnp.abs(raw))
                    near = jnp.minimum(jnp.abs(raw-floor), jnp.abs(raw-ceiling)) <= tolerance
                    near_count += jnp.sum(near)
                    splitting_count += jnp.sum(near & (jnp.abs(tangent) > tolerance))
                return jnp.stack((near_count, splitting_count))

            return jax.lax.map(linear, directions.T), jax.lax.map(clipping, directions.T)

        jacobians, clips = jax.lax.map(derivative, (values[anchors], tangents))
        return jax.lax.map(spectrum, values), jacobians, clips

    plan = copy(column.resolved_stream)
    plan.provenance = dict(plan.provenance)
    spectra, jacobians, clips = [], [], []

    def collect(nu, stellar, tables, *_unused):
        values, derivative, clipping = jax.block_until_ready(calculate(nu, stellar, tables, x, directions))
        values, derivative = np.asarray(values), np.asarray(derivative)
        if not np.all(np.isfinite(values)) or not np.all(np.isfinite(derivative)):
            raise FloatingPointError("Nonfinite batch spectrum or derivative")
        selection = slice(1, None) if spectra else slice(None)
        spectra.append(values[:, selection])
        jacobians.append(derivative[:, :, selection])
        clips.append(np.asarray(clipping))
        if on_chunk is not None:
            on_chunk(len(spectra), len(plan.chunks))
        return values[0]

    plan._column, plan._calculate = column, collect
    chemistry = column.chemistry(jnp.asarray(nodes[0]), parameters[0, 0], parameters[0, 1])
    plan.top_flux(column, nodes[0, :-1], nodes[0, -1], parameters[0], chemistry)
    predicted = np.stack([np.asarray(plan.prediction(column, row, 700.))
                          for row in np.concatenate(spectra, axis=-1)])
    jacobian = np.stack([np.stack([np.asarray(plan.prediction(column, row, 700.))
                                  for row in branch], axis=-1)
                         for branch in np.concatenate(jacobians, axis=-1)])
    clipping = np.sum(clips, axis=0)
    return predicted, jacobian, dict(
        all_chunk_coefficients_verified=plan.provenance["all_chunk_coefficients_verified"],
        chunk_count=len(spectra), near_clip_counts=clipping[:, :, 0].tolist(),
        splitting_clip_counts=clipping[:, :, 1].tolist(), resolving_power=700.)


def gaussian_statistics(predicted, observed, sigma, jacobian=None):
    """Use the supplied fixed diagonal errors for the entire spectrum."""
    predicted, observed, sigma = map(np.asarray, (predicted, observed, sigma))
    if (predicted.ndim != 1 or observed.shape != predicted.shape or sigma.shape != predicted.shape
            or not all(np.all(np.isfinite(a)) for a in (predicted, observed, sigma)) or np.any(sigma <= 0)):
        raise ValueError("Require matching finite spectra and positive uncertainties")
    residual = (observed - predicted) / sigma
    chi_square = float(residual @ residual)
    result = dict(chi_square=chi_square,
                  log_likelihood=float(-.5*(chi_square + np.sum(np.log(2*np.pi*sigma**2)))))
    if jacobian is not None:
        jacobian = np.asarray(jacobian)
        if jacobian.shape != (predicted.size, 3) or not np.all(np.isfinite(jacobian)):
            raise ValueError("Require a finite three-parameter spectral Jacobian")
        result["log_likelihood_gradient"] = (jacobian.T @ (residual / sigma)).tolist()
    return result
