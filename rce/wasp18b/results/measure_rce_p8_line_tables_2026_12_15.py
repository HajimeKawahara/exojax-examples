"""Measure sensitivity to the observation line tables at a corrected P8 root.

A likelihood calculation uses two sets of opacity tables. Only the
high-resolution table used after equilibration varies here. The corrected
thermal profile and its freshly measured derivative remain paired.
"""

import argparse
from copy import copy
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

import _rce_p7_cpu_2026_12_15 as setup
import _rce_p8_checked_column_2026_12_15 as checked
import _rce_p8_line_tables_2026_12_15 as tables
import _rce_wasp18b_p8_model as model
import _rce_wasp18b_streaming as stream
import rce_wasp18b_validation as validation
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify

CONFIGS = dict(native=(1, 1), pressure2=(2, 1), pressure4=(4, 1), temperature2=(1, 2), temperature4=(1, 4))
FILES = [__file__, tables.__file__, tables.core.__file__, setup.__file__, stream.__file__, validation.__file__,
         model.__file__, setup.ACCEPTANCE, setup.SAVED, setup.NOMINAL, setup.PLAN,
         ROOT/"examples/_rce_wasp18b.py", ROOT/"examples/_rce_observation.py",
         ROOT/"results/diagnose_rce_wasp18b_p8_initialization.py",
         ROOT/"results/diagnose_rce_wasp18b_p8_visible_equilibrium_merged.py"]
WIDTH = 512


def inputs(name):
    a = checked.anchor(name)
    zpath = ROOT/f"results/rce_p8_corrected_checks_2026-12-06_{name}_spectrum.npz"
    entry = pin(zpath)
    require(entry["sha256"] == read(checked.ARCHIVE)["archive"][str(zpath.relative_to(ROOT))],
            "Unpaired spectrum")
    with np.load(zpath) as z:
        ref = dict(z)
    require(np.array_equal(ref["temperature_K"][0], a.t) and np.array_equal(ref["parameters"][0], a.p)
            and np.array_equal(ref["temperature_response"], a.t[:,None]*a.response), "Different thermal inputs")
    files = checked.setup.unique_inputs([*map(pin, FILES), entry, *a.inputs])
    return a, ref, files


def checks(t, payload, cases):
    """Compare the local gathers to full pressure remapping and native interpolation."""
    worst = np.zeros(2)
    compact = jax.jit(tables.coefficients)
    for spec in cases:
        for inv, g, s, floor in payload.values():
            table = (inv, g[..., :16], s[..., :16], floor)
            reference = tables.reference(t, table, spec)
            actual = compact(t, table, spec)
            for j, r in enumerate(reference):
                val, truth = np.asarray(actual[j]), np.asarray(r)
                limit = max(float(np.max(abs(truth))), np.finfo(float).tiny)
                worst[j] = max(worst[j], np.max(abs(val-truth))/limit)
                require(np.isfinite(val).all() and np.isfinite(truth).all() and worst[j] < 1.e-8,
                        "Line opacity changed on direct replay")
    return worst.tolist()


def one_chunk(function, nu, star, payload, cases, args):
    outputs = []
    near = np.zeros(len(cases), dtype=np.int64)
    for i in range(0, len(nu), WIDTH):
        # Gather the last physical window twice if needed. Drop its leading
        # overlap before concatenation. Count near clips conservatively.
        end = min(i+WIDTH, len(nu))
        start = max(end-WIDTH, 0)
        segment = {k:(inv, g[..., start:end], d[..., start:end], floor)
                   for k, (inv, g, d, floor) in payload.items()}
        block = []
        for j, spec in enumerate(cases):
            flux, n, splits = jax.block_until_ready(
                function(nu[start:end], star[start:end], segment, spec, *args))
            require(not np.any(splits) and np.isfinite(flux).all(), "Invalid flux or split clip")
            near[j] += int(n)
            block.append(np.asarray(flux)[:, i-start:])
        outputs.append(np.stack(block))
    values = np.concatenate(outputs, axis=-1)
    require(values.shape == (len(cases), 4, len(nu)), "Incomplete group")
    return values, near.tolist()


def assemble(paths, plan, base, report):
    values = []
    for index, (path, expected) in enumerate(zip(paths, plan.grids, strict=True)):
        with np.load(verify(path)) as z:
            require(np.array_equal(z["nu"], expected) and z["index"] == index
                    and z["flux"].shape == (len(CONFIGS), 4, len(expected)), "Unpaired chunk")
            values.append(z["flux"][:, :, int(index != 0):])
    raw = np.concatenate(values, axis=2)
    require(raw.shape[-1] == len(plan.nu) == 681951, "Incomplete wavelength range")
    spectra = []
    for f in raw:
        spectra.append([np.asarray(plan.prediction(base, row, 700.)) for row in f])
    binned = np.array(spectra)
    require(binned.shape == (len(CONFIGS), 4, 121) and np.isfinite(binned).all(), "Incomplete bins")
    report.update(data=binned.tolist(), samples=len(plan.nu))


def run(name, output, previous, limit):
    start = perf_counter()
    a, ref, files = inputs(name)
    parts, chunks, checksums = [], [], []
    for p in previous:
        saved = read(p)
        require(saved["status"] == "segment" and saved["branch"] == name and saved["inputs"] == files
                and saved["parents"] == parts and saved["from"] == len(chunks) and saved["verified_segment"],
                "Inconsistent segment")
        parts.append(pin(p))
        chunks.extend(saved["chunks"])
        checksums.extend([saved["manifest"]])
    for item in [*files, *chunks, *parts]:
        verify(item)
    offset = len(chunks)
    require(0 <= offset < 84, "Invalid prefix")
    report = dict(schema="exojax.line-grid/1", branch=name, inputs=files, parents=parts,
        model_sha256=a.saved["model_fingerprint"]["sha256"], status="running", chunks=[], near=[],
        verified_segment=False, order=list(CONFIGS), global_convergence=False, **{"from":offset})

    def save(stage):
        report.update(stage=stage, seconds=perf_counter()-start)
        output.write_text(json.dumps(report, allow_nan=False))
        print(round(report["seconds"], 2), stage, flush=True)
        require(report["seconds"] < 27000., "Time limit")

    try:
        save("inputs")
        with setup.opened(report, save) as (base, context, nominal):
            column = validation.variant_column(base, a.saved["variant_case"])
            require(np.array_equal(column.nodes, a.saved["pressure_nodes_bar"]) and
                    np.array_equal(column.observation.fp_fs, ref["observed"]) and
                    np.array_equal(column.observation.uncertainty, ref["sigma"]) and
                    all(r == report["manifest"] for r in checksums), "Different retained model")
            plan = copy(base.resolved_stream)
            plan.provenance = dict(plan.provenance)
            require(plan.target_pressure is None and plan.temperature_indices is None
                    and np.array_equal(plan.pressure_indices, np.arange(32)) and len(plan.species) == 8
                    and len(plan.chunks) == len(plan.grids) == 84, "Expected original P7 line tables")
            nt = len(plan.source_temperature)
            settings = CONFIGS.values()
            cases = [tables.mapping(plan.source_pressure, column.pressure, nt, *step) for step in settings]
            for u, v in zip(cases[0][:3], column.resolved_stream.pressure_mapping, strict=True):
                np.testing.assert_array_equal(u, v)
            report.update(knots={key:[len(tables.retained(32, p)), len(tables.retained(nt, t))]
                                for key,(p,t) in CONFIGS.items()})
            args = tables.profile(column, a.t, a.p, ref["temperature_response"])
            transfer = tables.transfer(column)
            save("profile")
            # The reader is bound to the native grid. Its initial state
            # validates the reader only. Transfer always uses the state above.
            t = np.array(nominal["state"]["temperature"])
            bottom = nominal["state"]["bottom_temperature"]
            p = jnp.asarray(nominal["parameters"])
            gas = jax.jit(base.chemistry)(jnp.append(t, bottom), p[0], p[1])
            require(bool(jnp.all(gas.diagnostics.valid & gas.diagnostics.converged)), "Reader state")

            def collect(nu, star, payload, *_):
                index = offset+len(report["chunks"])
                if index == offset:
                    report["coefficient_control"] = checks(args[0][0][:-1], payload, cases)
                    save("control")
                f, n = one_chunk(transfer, nu, star, payload, cases, args)
                path = output.with_name(output.stem+f"_{index:02d}.npz")
                with path.open("xb") as stream_out:
                    np.savez(stream_out, index=index, flux=f, nu=nu)
                report["chunks"].append(pin(path))
                report["near"].append(n)
                save(f"chunk_{index}")
                return f[0, 0]

            subset = copy(plan)
            subset.provenance = dict(plan.provenance)
            subset.chunks = plan.chunks[offset:offset+limit]
            subset.grids = plan.grids[offset:offset+limit]
            subset._column, subset._calculate = base, collect
            with model.accepted_coefficient_reader(base, report):
                subset.top_flux(base, t, bottom, p, gas)
            require(subset.provenance["all_chunk_coefficients_verified"]
                    and len(report["chunks"]) == len(subset.chunks)
                    and report["coefficient_compatibility"]["reads"] == len(report["chunks"])*8,
                    "Incomplete checks")
            report["verified_segment"] = True
            if offset + len(report["chunks"]) == len(plan.chunks):
                assemble([*chunks, *report["chunks"]], plan, base, report)
        for k in ("coefficient_compatibility", "execution_adapter", "diffgrid_compatibility",
                  "merged_continuation_execution"):
            require(report[k]["restored"], "Unrestored context")
        for item in [*files, *chunks, *parts, *report["chunks"]]:
            verify(item)
        report["status"] = "complete" if "data" in report else "segment"
        save(report["status"])
    except BaseException as exc:
        report.update(status="incomplete", error=f"{type(exc).__name__}: {exc}")
        save("stopped")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("branch", choices=("a", "b"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--previous", type=Path, nargs="*", default=[])
    parser.add_argument("--limit", type=int, default=84)
    opt = parser.parse_args()
    require(1 <= opt.limit <= 84, "Invalid length")
    opt.output.touch(exist_ok=False)
    run(opt.branch, opt.output, opt.previous, opt.limit)
