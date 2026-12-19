"""Evaluate P7 fluxes and their first derivatives with one gas profile per root."""

from copy import copy
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from exojax.opacity.diffgrid.core import interpolate_log_cross_section
from preflight_rce_wasp18b_p8_opacity_completion import require


def prepare(column, workers=2):
    """Separate the common chemistry from the chunk-dependent transfer."""

    @jax.jit
    def state(x, tangents):
        def solve(y):
            t, p = jnp.exp(y[:-3]), y[-3:]
            return t, p, column.chemistry(t, p[0], p[1])

        value, action = jax.linearize(solve, x)
        return value, jax.lax.map(action, tangents)

    @jax.jit
    def calculate(nu, star, tables, value, directions):
        local = copy(column)
        local.nu, local.star_resolved = nu, star

        def flux(args):
            t, p, gas = args
            return local.fluxes(t[:-1], t[-1], p, gas, resolved=True, resolved_tables=tables).upward[0]

        def clipping(tangent):
            t = value[0][:-1]
            near, split = jnp.int32(0), jnp.int32(0)
            for inverse, grid, slopes, floor in tables.values():
                raw, change = jax.jvp(lambda u: interpolate_log_cross_section(u, inverse, grid, slopes),
                                      (t,), (tangent[:-1],))
                upper = jnp.log(jnp.finfo(raw.dtype).max) - jnp.log(jnp.asarray(2., raw.dtype))
                tol = 64*jnp.finfo(raw.dtype).eps*jnp.maximum(1., abs(raw))
                close = jnp.minimum(abs(raw-floor), abs(raw-upper)) <= tol
                near += jnp.sum(close)
                split += jnp.sum(close & (abs(change) > tol))
            return jnp.stack((near, split))

        f, action = jax.linearize(flux, value)
        return f, jax.lax.map(action, directions), jax.lax.map(clipping, directions[0])

    def batch(nodes, parameters, responses, on_chunk):
        values = []
        for t, p, dt in zip(nodes, parameters, responses, strict=True):
            x = jnp.r_[jnp.log(t), p]
            directions = jnp.c_[(np.asarray(dt)/t[:, None]).T, np.eye(3)]
            z, dz = jax.block_until_ready(state(x, directions))
            require(column.temperature_valid(t[:-1], t[-1], p)
                    and jnp.all(z[2].diagnostics.valid & z[2].diagnostics.converged), "Invalid gas state")
            values.append((z, dz))

        plan = copy(column.resolved_stream)
        plan.provenance = dict(plan.provenance)
        chunks = []

        def collect(nu, star, tables, *_):
            start = perf_counter()

            def apply(pair):
                return jax.tree.map(np.asarray, jax.block_until_ready(calculate(nu, star, tables, *pair)))

            f, j, clips = [np.stack(a) for a in zip(*pool.map(apply, values))]
            require(np.all(np.isfinite(f)) and np.all(np.isfinite(j)), "Invalid resolved responses")
            offset = int(bool(chunks))
            chunks.append((f[:, offset:], j[:, :, offset:], clips))
            on_chunk(len(chunks), len(plan.chunks), perf_counter()-start)
            return f[0]

        plan._column, plan._calculate = column, collect
        t, p, gas = values[0][0]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            plan.top_flux(column, t[:-1], t[-1], p, gas)
        flux, jacobian, checks = zip(*chunks)
        def predict(v):
            return np.asarray(plan.prediction(column, v, 700.))

        f = np.stack([predict(v) for v in np.concatenate(flux, axis=-1)])
        j = np.stack([np.stack([predict(v) for v in row], axis=-1)
                      for row in np.concatenate(jacobian, axis=-1)])
        clip = np.sum(checks, axis=0)
        return f, j, dict(all_chunk_coefficients_verified=plan.provenance["all_chunk_coefficients_verified"],
                          chunk_count=len(chunks), near_clip_counts=clip[:, :, 0].tolist(),
                          splitting_clip_counts=clip[:, :, 1].tolist(), resolving_power=700.)

    return batch
