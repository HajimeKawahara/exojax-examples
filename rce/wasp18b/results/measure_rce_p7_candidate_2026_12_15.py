"""Test local P7 equilibria and scores at data-informed initialization points.

The October prior design is retained. No covariance is inferred here.
Only use the observation fields of the December artifact.
"""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

import measure_rce_p7_bank_2026_12_15 as bank
from measure_rce_p7_bank_2026_12_15 import ROOT, job, pilot, pin, read, require, verify

DATA = ROOT / "results/rce_p8_corrected_checks_2026-12-06_a_spectrum.json"
REVIEW = ROOT / "mceg/studies/wasp18b/corrected.json"
STEPS = (1.e-4, 5.e-5)
DIRECTION = np.array([.4, -.3, .2])


def inputs():
    _, rows, sources = bank.inputs()
    reference = list(map(json.loads, pilot.controls.REFERENCE.read_text().splitlines()))
    meta, r = reference[0]["report"], reference[4]
    pilot.controls.verified()
    data = read(DATA)["observation"]
    require(pin(DATA)["sha256"] == read(REVIEW)["archive"][str(DATA.relative_to(ROOT))]
            and meta["observation_sha256"] == data["sha256"] and meta["sigma"] == data["uncertainty"]
            and meta["parameters"] == r["points"][0] and data["resolving_power"] == 700.,
            "Mismatched observation or nominal control")
    sources.extend(map(pin, [__file__, bank.__file__, DATA, REVIEW, pilot.controls.REFERENCE]))
    return meta, data, rows, sources, (meta["parameters"], r["prediction"][0], r["response"][0])


def location(meta, data, previous):
    """Propose a start using the measured score. No parameter is clipped."""
    t, f, j = map(np.asarray, previous)
    y, s = map(np.asarray, (data["observed"], data["uncertainty"]))
    q, r = np.linalg.qr(j/s[:, None], mode="reduced")
    step = np.linalg.solve(r, q.T @ ((y-f)/s))
    p = t + step
    require(np.all((p > meta["prior_lower"]) & (p < meta["prior_upper"])), "Start outside the box")
    return p


def stencil(center):
    return np.asarray([center + sign*h*DIRECTION for h in STEPS for sign in (-1, 1)])


def run(record, checkpoint):
    meta, data, anchors, files, previous = inputs()
    report = dict(inputs=files, scope="P7 initialization, seed comparison, nested probes and repeat.")
    with pilot.gas.opened(report, checkpoint) as (column, context, nominal):
        require(column.pressure.size == 32 and len(column.ckd) == 8 and all(
            report[k] == meta[k] for k in ("prior_lower", "prior_upper", "sigma", "parameters",
                    "observation_sha256", "manifest")), "Different P7 configuration")
        forward = job.blocks.prepare(column, context)
        native = job.host.host_solver(column.solver_arguments, dict(column.solver_options, max_iterations=1,
            max_active_set_iterations=1, valid_temperature=column.temperature_valid),
            context.bind(column.evaluate, column))
        report.update(internal_flux=float(column.internal_flux))
        record("model", report=report)
        seeds = {}
        seen = {}

        def root(i, p, role):
            if i not in seeds:
                x, u, mask = bank.seed(anchors[i])
                q, matrix = forward(x, u, derivative=True)
                seeds[i] = x, u, q, matrix, mask
                record("anchor", index=i, q=q, matrix=matrix)
            checkpoint(f"{role} {i} {p.tolist()}")
            row = job.solve(seeds[i], p, forward, native, report["internal_flux"], checkpoint)
            record("root", index=i, role=role, **row)
            return row

        def progress(i, count, seconds):
            if i == 1 or i%10 == 0 or i == count:
                checkpoint(f"resolved {i}/{count} {seconds:.3g} s")

        with job.model.accepted_coefficient_reader(column, report):
            spectra = pilot.controls.check.shared.prepare(column)
            for stage in range(4):
                if stage < 3:
                    point = location(meta, data, previous)
                    points = point[None, :]
                else:
                    points = stencil(point)
                require(np.all((points > meta["prior_lower"]) & (points < meta["prior_upper"])),
                        "Invalid probe")
                record("batch", stage=stage, points=points)
                roots = [root(0, p, "location" if stage < 3 else "probe") for p in points]
                f, j, details = spectra([r["temperature"] for r in roots], points,
                    [r["temperature_response"] for r in roots], progress)
                record("resolved", points=points, prediction=f, response=j, diagnostics=details)
                pilot.accept(points, f, j, details, seen)
                previous = points[0], f[0], j[0]
                checkpoint(f"measurements {len(seen)}")
            # Recompute after the probes. Check agreement independently of sign.
            root(11, point, "alternative")
            root(0, point, "repeat")
    require(all(report[k]["restored"] for k in ("execution_adapter", "merged_continuation_execution",
            "diffgrid_compatibility", "coefficient_compatibility")), "Unrestored controls")
    for item in files:
        verify(item)
    record("complete", report=report, evaluations=len(seen), hmc_ready=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    start = monotonic()
    with args.output.open("x") as stream:
        def checkpoint(stage):
            elapsed = monotonic()-start
            print(round(elapsed, 2), stage, flush=True)
            require(elapsed < 25200., "Part budget exhausted")

        def record(event, **fields):
            row = dict(event=event, elapsed_s=monotonic()-start, **fields)
            print(json.dumps(job.serializable(row), allow_nan=False), file=stream, flush=True)

        try:
            run(record, checkpoint)
        except Exception as error:
            record("failed", error=str(error))
            raise
