"""Stream resolved spectra and first-order responses through the P7 model.

The caller supplies checked RCE temperatures and dT/dp. Chunk verification,
transfer, seams, and the global R=700 observation response remain those of P7.
This host utility is for preflight checks; it is not a JIT HMC log density.
"""

from copy import copy

import jax
import jax.numpy as jnp
import numpy as np

from exojax.opacity.diffgrid.core import interpolate_log_cross_section


def make_streamed_response(column, *, resolving_power=700.):
    """Prepare a reusable ``response(nodes, parameters, dT_dp)`` host function."""

    @jax.jit
    def calculate(nu, stellar, tables, x, directions):
        local = copy(column)
        local.nu, local.star_resolved = nu, stellar

        def spectrum(value):
            t, p = jnp.exp(value[:-3]), value[-3:]
            chemistry = column.chemistry(t, p[0], p[1])
            return local.fluxes(t[:-1], t[-1], p, chemistry,
                                resolved=True, resolved_tables=tables).upward[0]

        value, linear = jax.linearize(spectrum, x)
        derivative = jax.lax.map(linear, directions.T)

        def clipping(direction):
            near_count, splitting_count = jnp.int32(0), jnp.int32(0)
            for inverse, grid, slope, floor in tables.values():
                raw, tangent = jax.jvp(lambda u: interpolate_log_cross_section(
                    jnp.exp(u), inverse, grid, slope), (x[:-4],), (direction[:-4],))
                ceiling = jnp.log(jnp.finfo(raw.dtype).max) - jnp.log(jnp.asarray(2., raw.dtype))
                tolerance = 64 * jnp.finfo(raw.dtype).eps * jnp.maximum(1., jnp.abs(raw))
                near = jnp.minimum(jnp.abs(raw-floor), jnp.abs(raw-ceiling)) <= tolerance
                near_count += jnp.sum(near)
                splitting_count += jnp.sum(near & (jnp.abs(tangent) > tolerance))
            return jnp.stack((near_count, splitting_count))

        return value, derivative, jax.lax.map(clipping, directions.T)

    def response(nodes, parameters, temperature_response):
        nodes, parameters, temperature_response = map(jnp.asarray,
                                                       (nodes, parameters, temperature_response))
        if nodes.ndim != 1 or parameters.shape != (3,) or temperature_response.shape != (nodes.size, 3):
            raise ValueError("Use all temperature nodes, three parameters, and a matching response matrix")
        if not np.all(np.isfinite(nodes)) or not np.all(np.isfinite(temperature_response)):
            raise ValueError("Require finite temperatures and certified first-order responses")
        plan = copy(column.resolved_stream)
        plan.provenance = dict(plan.provenance)
        directions = jnp.concatenate((temperature_response / nodes[:, None], jnp.eye(3)), axis=0)
        x = jnp.concatenate((jnp.log(nodes), parameters))
        tangents, clip_reports = [], []

        def collect(nu, stellar, tables, _temperature, _bottom, _parameters, _chemistry):
            value, derivative, clipping = jax.block_until_ready(calculate(nu, stellar, tables, x, directions))
            if not np.all(np.isfinite(derivative)):
                raise FloatingPointError("Nonfinite streamed spectral response")
            tangents.append(np.asarray(derivative)[:, 1:] if tangents else np.asarray(derivative))
            clip_reports.append(np.asarray(clipping))
            return value

        # A private copy uses the existing validated reader and exact seam policy.
        # The original plan's cached primal executable and provenance are untouched.
        plan._column, plan._calculate = column, collect
        chemistry = column.chemistry(nodes, parameters[0], parameters[1])
        flux = plan.top_flux(column, nodes[:-1], nodes[-1], parameters, chemistry)
        derivatives = np.concatenate(tangents, axis=1)
        predicted = np.asarray(plan.prediction(column, flux, resolving_power))
        jacobian = np.stack([np.asarray(plan.prediction(column, row, resolving_power))
                             for row in derivatives], axis=1)
        clips = np.sum(clip_reports, axis=0)
        return predicted, jacobian, dict(
            all_chunk_coefficients_verified=plan.provenance["all_chunk_coefficients_verified"],
            near_clip_counts=clips[:, 0].tolist(), splitting_clip_counts=clips[:, 1].tolist(),
            resolving_power=resolving_power,
        )

    return response
