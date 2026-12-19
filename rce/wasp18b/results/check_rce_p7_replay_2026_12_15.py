"""Replay all P7 spectra using arrays decoded from the frozen root records."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

import analyze_rce_p7_refresh_2026_12_15 as audit
from check_rce_p7_refresh_2026_12_15 import ROOT, first, job, pin, require, run, verify


PREFIX = ROOT/"results/rce_p7_candidate_2026_12_15_refresh_bound.jsonl"
SHA = ("c4a636108e6b3d24e1554a559ad63fba43a2d1f98942bc6f273e24d847814870",
       "6c47c912b105c77633b5997730d1c3d574af51020807cc5a5220ce1e41d30ce0")


def checked():
    sources = [pin(PREFIX), pin(PREFIX.with_suffix(".log"))]
    require(tuple(x["sha256"] for x in sources) == SHA, "Changed replay boundary")
    rows = first.rows(PREFIX)
    require(rows[-1]["event"] == "failed" and "log requires ndarray" in rows[-1]["error"]
            and rows[-2]["role"] == "repeat", "Unknown failure")
    prior = audit.review(PREFIX, partial=True)
    require(prior["repeat"]["identical"] and prior["alternative"]["passed"], "Incomplete physical roots")
    return rows[:-1], dict(driver=pin(__file__), sources=sources, interruption=rows[-1]["error"])


def measure(path):
    start = monotonic()
    rows, continuation = checked()
    meta, _, _, files, _ = run.inputs()
    report = dict(inputs=files, retry=pin(audit.retry.__file__), continuation=continuation)
    with path.open("x") as out:
        def checkpoint(stage):
            elapsed = monotonic()-start
            print(round(elapsed, 2), stage, flush=True)
            require(elapsed < 18000., "Spectrum budget")

        def write(row):
            print(json.dumps(job.serializable(row), allow_nan=False), file=out, flush=True)

        for item in rows:
            write(item)
        with run.pilot.gas.opened(report, checkpoint) as (column, context, nominal):
            report.update(internal_flux=float(column.internal_flux))
            job.blocks.prepare(column, context)
            job.host.host_solver(column.solver_arguments, dict(column.solver_options, max_iterations=1,
                max_active_set_iterations=1, valid_temperature=column.temperature_valid),
                context.bind(column.evaluate, column))
            for k in ("runtime", "sigma", "observation_sha256", "internal_flux", "manifest",
                      "prior_lower", "prior_upper", "parameters"):
                require(meta[k] == job.serializable(report[k]), "Changed atmosphere field "+k)
            roots = [r for r in rows[:18] if r["event"] == "root"]
            roots[2] = rows[-1]
            points = np.array([r["parameters"] for r in roots])
            require(points.shape == (7, 3), "Wrong spectrum set")
            with job.model.accepted_coefficient_reader(column, report):
                spectra = run.pilot.controls.check.shared.prepare(column)
                f, j, details = spectra(np.array([r["temperature"] for r in roots]), points,
                    np.array([r["temperature_response"] for r in roots]),
                    lambda i, n, s: checkpoint(f"repeat {i}/{n} {s:.3g} s") if i%10 == 0 or i in (1,n) else None)
                run.pilot.accept(points, f, j, details, {})
                write(dict(event="repeat_spectra", elapsed_s=monotonic()-start, points=points,
                           prediction=f, response=j, diagnostics=details))
        for source in files+continuation["sources"]:
            verify(source)
        write(dict(event="complete", elapsed_s=monotonic()-start, report=report,
                   initialization=first.rule(), hmc_ready=False))


def review(path):
    rows, record = checked()
    actual = first.rows(path)
    require(actual[:-2] == rows and actual[-1]["report"]["continuation"] == record,
            "Missing or changed physical prefix")
    result = audit.review(path)
    result["continuation"] = record
    result["archive"][str(Path(__file__).resolve().relative_to(ROOT))] = pin(__file__)["sha256"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--review", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.review:
        result = review(args.path.resolve())
        print(result["proposed_start_checked"], result["spectral_replay"], result["alternative"])
        if args.output:
            with args.output.open("x") as out:
                print(json.dumps(result, indent=2, allow_nan=False), file=out)
    else:
        measure(args.path)
