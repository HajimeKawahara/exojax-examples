"""Pass a seeded Gaussian score back through the actual P7 resolved transfer.

Both an independent reverse calculation and the three forward responses
use every original coefficient table and the same global R=700 operator.
The score corresponds to a synthetic observation with the supplied errors.
"""

import argparse
from copy import copy
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

import _rce_p7_centered_2026_12_15 as gas
import check_rce_p7_device_2026_12_15 as device
import _rce_wasp18b as physical
from _rce_wasp18b_p8_model import accepted_coefficient_reader
from _rce_observation import pixel_flux_ratio
from _rce_chemistry import ChemistryState
from exojax.opacity.diffgrid.core import interpolate_log_cross_section
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, read, require, pin, verify
from rce_wasp18b_validation import serializable


def instruments(column, score):
    """The fixed stellar denominator makes the instrument response linear."""
    plan = column.resolved_stream
    column.check_response_coverage(700.)
    star = physical.response_samples(column.stellar.nu_cm1, column.stellar.surface_flux_per_cm1,
                                    column.pixel_nu, 700.)

    def observe(flux):
        return pixel_flux_ratio(column.W, physical.response_samples(plan.nu, flux, column.pixel_nu, 700.),
                                star, column.area_ratio)

    weights = jax.linear_transpose(observe, jnp.zeros(plan.nu.shape))(jnp.asarray(score))[0]
    check = np.sin(np.arange(weights.size, dtype=float)/100.)
    np.testing.assert_allclose(weights@check, score @ plan.prediction(column, check, 700.),
                               atol=1.e-12, rtol=1.e-11)
    return np.asarray(weights)


def transfer(column):
    @jax.jit
    def composition(x):
        t, p = x[:-3], x[-3:]
        state = column.chemistry(t, p[0], p[1])
        return (t, p, *state[:-1]), state.diagnostics

    @jax.jit
    def chunk(nu, star, tables, u, diag, du, weights):
        local = copy(column)
        local.nu, local.star_resolved = nu, star

        def spectrum(fields):
            t, p, *abundances = fields
            state = ChemistryState(*abundances, diag)
            flux = local.fluxes(t[:-1], t[-1], p, state, resolved=True, resolved_tables=tables)
            return flux.upward[0]

        # Reuse the traced derivatives in all three forward directions.
        f, action = jax.linearize(spectrum, u)
        columns = jax.lax.map(action, du)
        adjoint = jax.linear_transpose(action, u)(weights)[0]
        t = u[0][:-1]
        splits = jnp.int64(0)
        for inv, grid, slopes, floor in tables.values():
            raw, dx = jax.jvp(lambda t: interpolate_log_cross_section(t, inv, grid, slopes),
                              (t,), (jnp.ones_like(t),))
            eps = 64*jnp.finfo(raw.dtype).eps*jnp.maximum(1., abs(raw))
            hi = jnp.log(jnp.finfo(raw.dtype).max)-jnp.log(jnp.asarray(2., raw.dtype))
            near = jnp.minimum(abs(raw-floor), abs(raw-hi)) <= eps
            splits += jnp.sum(near & (abs(dx) > eps))
        return f, columns, adjoint, splits

    def compute(t, p, dt, score, checkpoint):
        require(column.temperature_valid(t[:-1], t[-1], p), "Invalid spectral inputs")
        x = jnp.r_[t, p]
        fields, pull, diag = jax.vjp(composition, x, has_aux=True)
        require(jnp.all(diag.valid & diag.converged), "Invalid composition")
        directions = jnp.vstack((jnp.asarray(dt), jnp.eye(3)))
        du = jax.vmap(lambda v: jax.jvp(composition, (x,), (v,), has_aux=True)[1])(directions.T)
        plan = copy(column.resolved_stream)
        plan.provenance = dict(plan.provenance)
        weights = instruments(column, score)
        projected, partials = [], []
        used = 0

        def collect(nu, star, tables, *_):
            nonlocal used
            seam = int(used != 0)
            count = len(nu) - seam
            # Only the earlier value contributes at each shared endpoint.
            incoming = np.pad(weights[used:used+count], (seam, 0))
            f, direct, partial, splits = jax.block_until_ready(
                chunk(nu, star, tables, fields, diag, du, incoming))
            require(splits == 0 and np.isfinite(direct).all(), "Clipping split or invalid derivatives")
            projected.append(np.asarray(direct)[:, seam:])
            partials.append(jax.tree.map(np.asarray, partial))
            used += count
            if len(projected) in (1, 84) or len(projected) % 10 == 0:
                checkpoint("chunk_" + str(len(projected)))
            return f

        plan._calculate, plan._column = collect, column
        top = plan.top_flux(column, t[:-1], t[-1], p, ChemistryState(*fields[2:], diag))
        require(used == len(plan.nu) and len(projected) == len(plan.chunks) and plan.provenance["all_chunk_coefficients_verified"],
                "Incomplete coefficient stream")
        total = jax.tree.map(lambda *a: np.sum(a, axis=0), *partials)
        g = np.asarray(pull(total)[0])
        reverse = g[-3:] + dt.T @ g[:-3]
        f = np.asarray(plan.prediction(column, top, 700.))
        jac = np.stack([np.asarray(plan.prediction(column, y, 700.)) for y in np.concatenate(projected, axis=1)], axis=1)
        direct = jac.T @ score
        require(np.all(np.isfinite(g)) and np.isfinite(f).all() and np.isfinite(jac).all(),
                "Invalid measured gradient")
        np.testing.assert_allclose(direct, reverse, atol=1.e-8, rtol=1.e-9)
        np.testing.assert_allclose(score@f, weights@top, atol=1.e-10, rtol=1.e-10)
        return dict(prediction=f, jacobian=jac, direct=direct, adjoint=reverse, partials=g,
                    samples=used, chunks=len(projected), splits=0, score=score)
    return compute

def run(output):
    refs, dependencies = device.controls()
    before = gas.setup.NOMINAL
    source = read(before)
    files = [__file__, before, ROOT/"examples/_rce_wasp18b_streaming.py",
             ROOT/"examples/_rce_chemistry.py", ROOT/"examples/_rce_observation.py",
             ROOT/"results/_rce_wasp18b_p8_model.py", ROOT/"src/exojax/opacity/diffgrid/core.py"]
    start = perf_counter()
    store = dict(schema="exojax.p7-pullback/1", inputs=[*dependencies, *map(pin, files)], status="running",
                 seed=20261014, resolving_power=700., results=[], hmc_ready=False)

    def save(stage):
        store.update(stage=stage, seconds=perf_counter()-start)
        print(round(store["seconds"], 2), stage, flush=True)
        output.write_text(json.dumps(serializable(store), allow_nan=False))

    try:
        with gas.opened(store, save) as (column, context, nominal):
            require(len(column.resolved_stream.chunks) == 84 and len(column.lbl) == 8
                    and source["passed"] and source["evaluations"][0] == nominal, "Different P7 data")
            compute = transfer(column)
            sigma = np.array(store["sigma"])
            score = np.random.default_rng(store["seed"]).normal(size=len(sigma))/sigma
            with accepted_coefficient_reader(column, store):
                for r in refs:
                    save(r["name"])
                    jac = np.array(r["record"]["temperature_response"])
                    value = compute(r["t"], r["p"], jac, score, save)
                    row = dict(value, name=r["name"], parameters=r["p"], temperature=r["t"],
                               temperature_response=jac, observed=value["prediction"]+sigma**2*score)
                    store["results"].append(row)
                    if r["name"] == "prior_00":
                        error = np.max(abs(value["prediction"]-nominal["prediction"])/sigma)
                        require(error <= 1.e-6, "Nominal spectrum changed")
                        diff = np.array(value["jacobian"])-nominal["spectral_jacobian"]
                        relative = np.linalg.norm(diff/sigma[:, None], axis=0) / np.linalg.norm(
                            value["jacobian"]/sigma[:, None], axis=0)
                        require(max(relative) <= 1.e-4, "Nominal gradient changed")
                        row.update(spectrum_error_sigma=error, relative_column_errors=relative)
                    save("measured_" + r["name"])
        require(context.restored and all(store[k]["restored"] for k in
            ("execution_adapter", "merged_continuation_execution", "diffgrid_compatibility", "coefficient_compatibility"))
            and store["coefficient_compatibility"]["reads"] == 2*8*84, "Unverified execution")
        for item in store["inputs"]:
            verify(item)
        store.update(status="complete")
        save("complete")
    except BaseException as exc:
        store.update(status="incomplete", error=f"{type(exc).__name__}: {exc}")
        save("stopped")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.touch(exist_ok=False)
    run(args.output)
