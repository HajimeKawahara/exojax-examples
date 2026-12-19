"""Carry ordering uncertainty through the physical P7 fluxes and implicit solve.

Test the two device anchors, or the states of an audited P7 trajectory.
Hold the empirical active mask, temperature intervals and probabilities fixed.
"""

import argparse
from copy import copy
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

import check_rce_p7_device_2026_12_15 as device
import _rce_wasp18b_branches as branch
import _rce_wasp18b as physical
from exojax.opacity.ckd import mixing
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify
import tie_response


WIDTH = 251
FILES = [__file__, branch.__file__, physical.__file__, mixing.__file__, tie_response.__file__,
         ROOT/"tests/rce_study/test_tie_response.py", ROOT/"examples/_rce_broadband.py"]


def inputs(archive=None, path=None):
    controls, files = device.controls()
    files.extend(map(pin, FILES))
    if path is None and archive is None:
        return [dict(name=r["name"], t=r["t"], p=r["p"], mask=r["mask"],
                     matrix=np.asarray(r["record"]["residual_jacobian"]),
                     response=np.asarray(r["record"]["log_temperature_response"]),
                     flux=r["record"]["state"]["radiative_flux"]) for r in controls], files

    evidence = read(archive)
    require(pin(path)["sha256"] == evidence["archive"][str(path.resolve().relative_to(ROOT))],
            "Unreviewed trial")
    records = list(map(json.loads, path.read_text().splitlines()))
    require(records[-1]["event"] == "complete" and
            (evidence.get("proposed_start_checked") or evidence.get("numerical_replay_passed")),
            "Only use an audited pilot or initialization")
    files += [pin(path), pin(archive)]
    values = []
    for i, row in enumerate(r for r in records if r["event"] == "root"):
        s = row["native"]
        mask = np.array(s["convective_mask"])
        t = np.array(row["temperature"])
        require(s["iterations"] == s["status"] == 0 and s["converged"] and row["margin"] > 1.
                and t.shape == (33,) and s["temperature"]+[s["bottom_temperature"]] == t.tolist(),
                "Uncertified model")
        idx = np.r_[0, np.where(mask, np.arange(33, 65), np.arange(1, 33))]
        scale = np.r_[.1, np.where(mask, 1.e-8, .1)]
        values.append(dict(name=str(i), t=t, p=np.array(row["parameters"]), mask=mask,
                           matrix=np.array(row["jacobian"])[idx]/scale[:, None],
                           response=np.array(row["temperature_response"])/t[:, None], flux=s["radiative_flux"]))
    require(len(values) == len(evidence["states"]), "Some states were not screened")
    return values, files


def evaluate(column, index, u, p):
    """Compute the fixed-order flux and elementwise slope radii in a band group."""
    local = copy(column)
    for key in ("band_nodes", "band_widths", "star_bands"):
        setattr(local, key, jax.lax.dynamic_slice_in_dim(getattr(column, key), index, WIDTH))
    local.ckd = {}
    for key, opacity in column.ckd.items():
        g = opacity.ckd_info.log_kggrid
        local.ckd[key] = copy(opacity)
        local.ckd[key].ckd_info = replace(opacity.ckd_info,
            log_kggrid=jax.lax.dynamic_slice_in_dim(g, index, WIDTH, axis=g.ndim-1))

    depths, push = jax.linearize(lambda y, q: branch.species_depths(local, y, q), u, p)
    directions = jnp.vstack((jnp.ones_like(u), jnp.zeros((2, u.size))))
    pars = jnp.vstack((jnp.zeros(3), jnp.eye(3)[:2]))
    slopes = jax.lax.map(lambda v: push(*v), (directions, pars))
    # Molecular opacities use local temperature, metal abundance and C/O.
    # Check that a patterned temperature perturbation plus a unit irradiation
    # perturbation equals the indicated layer-local response.
    wave = jnp.sin(jnp.arange(u.size)+.25)
    expected = slopes[0]*wave[None, :-1, None, None]
    err = jnp.max(abs(push(wave, jnp.eye(3)[2])-expected)/(1.+abs(expected)))
    bands = jax.vmap(jax.vmap(tie_response.envelope, in_axes=(0, 0, None)), in_axes=(0, 0, None))
    mixed, radii, counts = bands(depths.transpose(1, 3, 0, 2), slopes.transpose(2, 4, 1, 0, 3),
                                 local.g_weights)
    mixed = mixed.transpose(0, 2, 1)
    radii = radii.transpose(0, 3, 1, 2)
    native = mixing.mix_ckd_rorr(depths, local.g_weights)
    t = jnp.exp(u)
    gas = local.chemistry(t, p[0], p[1])
    continuum = physical.continuum_optical_depth(local.band_nodes.ravel(), t[:-1], local.pressure,
        local.boundaries, gas, local.chemistry.species, local.settings.gravity_cgs, local.cia)
    continuum = jnp.sum(continuum.reshape((t.size-1,)+local.band_nodes.shape)*local.band_weights, axis=-1)

    def flux(x):
        partial = copy(local)
        partial.optical_depth = lambda *args, **kwargs: x+continuum[:, None, :]
        return partial.net_flux(t[:-1], t[-1], p, gas)

    f, pull = jax.vjp(flux, mixed)

    def boundary(unit):
        # Include both thermal transport and scattered starlight.
        absolute = abs(pull(unit)[0])
        per_layer = (absolute[..., None]*radii).sum(axis=(1, 2))
        return jnp.r_[per_layer[:, 0], 0., per_layer[:, 1:].sum(axis=0), 0.]

    propagated = jax.lax.map(boundary, jnp.eye(len(f)))
    return (f, propagated, counts.sum(axis=(0, 1)), radii.max(axis=(0, 1, 2)),
            jnp.max(abs(mixed-native)), err, jnp.all(gas.diagnostics.valid & gas.diagnostics.converged))


def analyze(case, rows):
    t, mask, response = case["t"], case["mask"], case["response"]
    matrix = case["matrix"]
    values, errors, counts, raw, replay, locality = (np.asarray([r[k] for r in rows]) for k in
        ("flux", "radii", "counts", "depth", "replay", "locality"))
    closure = float(np.max(abs(values.sum(axis=0)-case["flux"])))
    require(len(rows)*WIDTH == 5522 and closure < .001 and replay.max() == 0. and locality.max() < 1.e-9
            and np.all(errors >= 0.) and np.all(counts[:, 0] >= counts[:, 1]), "Invalid transfer sensitivity")
    # The stability rows are independent of molecular optical depth.
    e = errors.sum(axis=0)/.1
    e[1:][mask] = 0.
    a, b = matrix[:, :len(t)], matrix[:, len(t):]
    norm, defect, bound = tie_response.implicit(a, b, response, e)
    normalized = np.max(defect, axis=0)/(1.e-10+1.e-8*np.max(abs(b), axis=0))
    scaled = t[:, None]*bound/(.005+.005*abs(t[:, None]*response))
    return dict(name=case["name"], active=int(mask.sum()), closure=closure,
                exact_pairs=int(counts[:, 0].sum()), unequal_slopes=int(counts[:, 1].sum()),
                depth_bounds=raw.max(axis=0).tolist(), maximum_locality_error=float(locality.max()),
                feedback=norm, normalized_defect=normalized.tolist(),
                temperature_bound_K_per_parameter=np.max(t[:, None]*bound, axis=0).tolist(),
                scaled_temperature_bound=scaled.max(axis=0).tolist(),
                below_tolerances=bool(max(np.max(normalized), np.max(scaled)) <= 1.))


def run(output, source, archive):
    clock = perf_counter()
    cases, inputs_used = inputs(archive, source)
    report = dict(schema="exojax.p7-tied-slopes/1", status="running", inputs=inputs_used,
                  strict_smoothness_certified=False, results=[])

    def save(stage):
        report.update(stage=stage, seconds=perf_counter()-clock)
        output.write_text(json.dumps(report, allow_nan=False))
        print(round(report["seconds"], 2), stage, flush=True)
        require(report["seconds"] < 27000., "Time budget")

    try:
        for item in inputs_used:
            verify(item)
        with device.gas.opened(report, save) as (column, context, _):
            opts = column.solver_options
            require(opts["flux_atol"] == .1 and opts["flux_rtol"] == 0. and opts["stability_atol"] == 1.e-8
                    and len(column.band_widths) == 5522 and len(column.ckd) == 8, "Changed settings")
            function = context.bind(lambda *args: evaluate(column, *args), column)
            save("compiling")
            action = function.lower(0, np.log(cases[0]["t"]), cases[0]["p"]).compile()
            memory = action.memory_analysis()
            report["memory"] = {k:int(getattr(memory, k)) for k in (
                "argument_size_in_bytes", "temp_size_in_bytes", "output_size_in_bytes")}
            save("compiled")
            for case in cases:
                p, u = case["p"], np.log(case["t"])
                margins = branch.temperature_margins(column, case["t"])
                require(margins["domain_K"] > 0. and min(margins["table_knots_K"].values()) > 0.,
                        "Test point at another interpolation boundary")
                rows = []
                report["results"].append(dict(name=case["name"], margins=margins, bands=rows))
                for i in range(0, 5522, WIDTH):
                    result = jax.block_until_ready(action(i, u, p))
                    require(bool(result[-1]), "Invalid gas")
                    keys = ("flux", "radii", "counts", "depth", "replay", "locality")
                    rows.append({k:np.asarray(x).tolist() for k, x in zip(keys, result[:-1], strict=True)})
                    save(f'{case["name"]}_{i+WIDTH}')
                report["results"][-1]["comparison"] = analyze(case, rows)
        require(context.restored, "Unrestored bindings")
        for item in inputs_used:
            verify(item)
        report.update(status="complete", restored=True)
        save("complete")
    except BaseException as exc:
        report.update(status="incomplete", error=f"{type(exc).__name__}: {exc}")
        save("stopped")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    require((args.source is None) == (args.archive is None), "Incomplete root reference")
    args.output.touch(exist_ok=False)
    run(args.output, args.source, args.archive)
