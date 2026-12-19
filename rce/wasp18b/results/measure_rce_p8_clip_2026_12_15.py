"""Resolve near-boundary flags in the unchanged P8 observation model.

For each location in the widened search, evaluate both possible slopes
through the cell source and the global detector operator. Report the
sensitivity even when it disappears on adding it to the full Jacobian.
"""

import argparse
from copy import copy
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import jax
import jax.numpy as jnp
import numpy as np

import clip_margin
import locate_rce_p8_clip_2026_12_15 as scan
import read_rce_p8_clip_2026_12_15 as reader
import replay_rce_p8_line_tables_2026_12_15 as cells
from locate_rce_p8_clip_2026_12_15 import ROOT, model, pin, read, require, setup, stream, tables, verify


def validate(location):
    r = read(location)
    saved = read(verify(r["source"]))
    d = saved["diagnostics"]
    require(r["verified"] and r["chunks"] == 84 and d == r["diagnostics"] and 0 < len(r["events"]) <= 256
            and r["diffgrid_compatibility"]["restored"] and r["coefficient_compatibility"]["restored"]
            and r["coefficient_compatibility"]["reads"] == 672 and r["root"] == saved["root"]
            and d["near_clip_counts"] == [[r["near"]]*3] and [r["split"]] == d["splitting_clip_counts"]
            and min(r["split"]) > 0, "Near-clip scan differs from original spectrum")
    for item in r["inputs"]:
        verify(item)
    return r, saved


def collect(plan, p, rows, logt, directions, report):
    """Reread the full source coefficients and select independent wavenumbers."""
    mapping = stream.pressure_interpolation(plan.source_pressure, p)
    parts = {name: [] for name in plan.species}
    pressure = [jnp.asarray(m) for m in mapping]
    indexes = np.array([r["chunk"] for r in rows])
    require(np.all(np.diff(indexes) >= 0), "Unordered locations")
    for k in np.unique(indexes):
        which = np.flatnonzero(k == indexes)
        for key in plan.species:
            original = scan.checked(plan, k, key)
            inv, f, g, floor = original
            for i in which:
                v = rows[i]
                if v["species"] == key:
                    loc = scan.detail(original, plan.grids[k], mapping, v["row"], v["column"],
                                      v["inverse_index"], logt, directions)
                    require(dict(loc, chunk=v["chunk"], species=key) == v, "Changed clipping event")
            cols = np.array([rows[i]["column"] for i in which])
            parts[key].append((inv, *(np.take(np.asarray(z), cols, axis=-1) for z in (f, g)), floor))
    result = {}
    for key, values in parts.items():
        inv, _, _, floor = values[0]
        require(all(np.array_equal(v[0], inv) and v[3] == floor for v in values), "Changed opacity scale")
        grids = [stream.resample_pressure_values(jnp.asarray(np.concatenate([r[j] for r in values], axis=-1)),
                  pressure) for j in (1, 2)]
        result[key] = (inv, *grids, floor)
    report["selected_archives"] = int(len(np.unique(indexes))*len(plan.species))
    return result


def effects(column, value, directions, payload, events):
    """Compare flat, native and full log opacity derivatives at exactly the same temperature."""
    nu = np.array([r["nu"] for r in events])
    star = column.stellar.at(nu)
    ids = np.array([list(column.lbl).index(r["species"]) for r in events])
    row = np.array([r["row"] for r in events])
    idx = np.arange(len(row))

    def flux(z, opacity):
        local = copy(column)
        local.nu, local.star_resolved = jnp.asarray(nu), star
        local.lbl = {k: tables.Matrix(opacity[k]) for k in column.lbl}
        t, p, gas = z
        return local.fluxes(t[:-1], t[-1], p, gas, resolved=True).upward[0]

    @jax.jit
    def evaluate(z, dz, coeffs):
        t = z[0][:-1]
        xs, dx, dy, perturb = {}, {}, {}, {}
        for j, key in enumerate(column.lbl):
            table = coeffs[key]
            xs[key], dx[key] = jax.jvp(lambda u: tables.core.cross_section_matrix(u, *table),
                                        (t,), (jnp.ones_like(t),))
            _, dy[key] = jax.jvp(lambda u: tables.core.interpolate_log_cross_section(u, *table[:3]),
                                  (t,), (jnp.ones_like(t),))
            perturb[key] = jnp.zeros_like(xs[key]).at[row, idx].set(
                jnp.where(ids == j, xs[key][row, idx], 0.))
        primal, push = jax.linearize(flux, z, xs)
        sensitivity = jax.jvp(lambda ins: flux(z, ins), (xs,), (perturb,))[1]

        def choices(v):
            native = {k: m*v[0][:-1, None] for k, m in dx.items()}
            top = {k: perturb[k]*dy[k]*v[0][:-1, None] for k in native}
            flat = {k: jnp.where(perturb[k] > 0., 0., native[k]) for k in native}
            full = {k: jnp.where(perturb[k] > 0., top[k], native[k]) for k in native}
            return jnp.stack([push(v, variant) for variant in (native, flat, full)])

        return primal, sensitivity, jax.lax.map(choices, dz)

    return [np.asarray(v) for v in evaluate(value, directions, payload)]


def detector(plan, base, events):
    """Each spectral element contributes linearly after resolving its flux."""
    vectors = []
    for event in events:
        cols = np.flatnonzero(plan.nu == event["nu"])
        require(len(cols) == 1, "Ambiguous line coordinate")
        beam = np.zeros(len(plan.nu))
        beam[cols[0]] = 1.
        vectors.append(np.asarray(plan.prediction(base, beam, 700.)))
    return np.asarray(vectors)


def assess(data, events):
    t, jac, sigma = (np.asarray(data[k]) for k in ("temperature", "jacobian", "sigma"))
    nu, sensitivity, observed = (np.asarray(data[k]) for k in ("primal", "sensitivity", "detector"))
    choices = np.array(data["choices"])
    require(choices.shape == (3, 3, len(events)) and observed.shape == (len(events), 121)
            and sensitivity.shape == nu.shape == (len(events),) and jac.shape == (121, 3)
            and all(np.isfinite(u).all() for u in (choices, jac, t, sigma, sensitivity, nu, observed))
            and np.all(nu > 0.) and np.all(sigma > 0.), "Missing spectral derivative")
    intervals = [clip_margin.interval(v, t[v["row"]], 2.e-8) for v in events]
    # No cancellation between wavenumbers. Cover both the measured jump
    # and the largest log opacity slope anywhere in the small interval.
    change = np.abs([v["direction"] for v in events])
    limit = np.asarray([v["maximum_slope"] for v in intervals])
    direct = np.ptp(choices, axis=1).T
    total = np.maximum(direct, np.abs(sensitivity*limit)[:, None]*change)
    propagated = np.abs(observed.T)@total
    same = bool(np.array_equal(jac+propagated, jac) and np.array_equal(jac-propagated, jac))
    return dict(intervals=intervals, maximum_derivative_per_sigma=float(np.max(propagated/sigma[:, None])),
                maximum_jump_in_spacing=float(np.max(propagated/abs(np.spacing(jac)))),
                all_sides_resolved=all(v["side"] != "unresolved" for v in intervals),
                bitwise_unchanged=same, alternative_flux_derivatives_equal=bool(np.all(direct == 0.)),
                controls=int(np.count_nonzero(sensitivity)), peak_sensitivity=float(max(abs(sensitivity))))


def measure(location, output):
    start = monotonic()
    r, saved = validate(location)
    root = read(verify(saved["root"]))
    name = saved["branch"]
    a, _, files = cells.run.inputs(name)
    report = dict(schema="exojax.p8-clip-transfer/1", location=pin(location), source=r["source"],
        inputs=[*r["inputs"], *files, *map(pin, [__file__, cells.__file__, reader.__file__,
             clip_margin.__file__, cells.previous.__file__, cells.source.__file__, cells.source.cell.__file__])])
    with output.open("x"):
        pass

    def checkpoint(stage):
        report.update(seconds=monotonic()-start, stage=stage)
        output.write_text(json.dumps(report, allow_nan=False))
        print(round(report["seconds"], 2), stage, flush=True)
        require(report["seconds"] < 7200., "Transfer budget")

    with np.load(verify(saved["measurements"])) as z:
        t, p, dt = z["temperature_K"][0], z["parameters"][0], z["temperature_response"]
        jac, sigma = z["spectral_jacobian"], z["sigma"]
    require(np.array_equal(t, root["points"][0]["temperature_K"])
            and np.array_equal(p, root["points"][0]["parameters"])
            and root["model_fingerprint"] == saved["model_fingerprint"] == a.saved["model_fingerprint"],
            "Changed physical root")
    events = r["events"]
    logt = np.log(t)
    checkpoint("checked")
    with cells.active(name), setup.opened(report, checkpoint) as (base, context, nominal):
        column = cells.run.validation.variant_column(base, a.saved["variant_case"])
        plan = base.resolved_stream
        require(np.array_equal(column.nodes, root["pressure_nodes_bar"]) and r["manifest"] == report["manifest"]
                and sha256(json.dumps(plan.provenance["file_sha256"],
                    sort_keys=True).encode()).hexdigest() == r["verified_tables_sha256"], "Changed opacity inputs")
        actual = np.asarray(jnp.exp(jnp.asarray(logt)))
        value, tangent = tables.profile(column, actual, p, dt*actual[:, None]/t[:, None])
        checkpoint("physical_profile")
        with model.accepted_coefficient_reader(base, report):
            payload = collect(plan, np.asarray(column.pressure), events, logt, dt/t[:, None], report)
        checkpoint("checked_tables")
        primal, s, c = effects(column, value, tangent, payload, events)
        checkpoint("transfer")
        response = detector(plan, base, events)
    require(all(report[k]["restored"] for k in ("coefficient_compatibility", "execution_adapter",
            "diffgrid_compatibility", "cell_source_reconstruction", "merged_continuation_execution"))
            and report["coefficient_compatibility"]["reads"] == report["selected_archives"], "Reader not restored")
    path = output.with_suffix(".npz")
    with path.open("xb") as f:
        np.savez(f, temperature=t, jacobian=jac, sigma=sigma, primal=primal, sensitivity=s,
                 choices=c, detector=response)
    with np.load(path) as data:
        report.update(measurements=pin(path), comparison=assess(data, events))
    for item in [*report["inputs"], report["source"], report["location"]]:
        verify(item)
    checkpoint("complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("location", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    measure(args.location, args.output)
