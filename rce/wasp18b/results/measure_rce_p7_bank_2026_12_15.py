"""Three bounded P7 prior checks with independent, preassigned anchor seeds."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

import check_rce_p7_bank_2026_12_15 as check
import run_rce_p7_pilot_2026_12_15 as pilot
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify


job = pilot.job
CONTROL = ROOT / "results/rce_p7_bank_2026_12_15_chemistry.json"
STEPS = (0., 5.e-5, 1.e-4, 2.e-4)
PROBES = (2, 10, 13, 18, 12, 24)
GROUPS = (((2,), (10,), (13,), (0, 1, 3)),
          ((18,), (12,), (24,), (4, 5, 6)),
          ((7, 8, 9), (11, 14, 15), (16, 17, 19), (20, 21, 22), (23, 25, 26)))


def inputs():
    original, bank, files = check.inputs()
    control = read(CONTROL)
    require(control["passed"] and control["inputs"] == files, "Unverified P7 chemistry")
    active = [i for i, r in enumerate(bank) if any(r["state"]["convective_mask"])]
    hot = int(np.argmax([r["maximum_K"] for r in control["centered"]]))
    cold = int(np.argmin([r["minimum_K"] for r in control["centered"]]))
    require((*active, hot, cold) == PROBES
            and sorted(i for part in GROUPS for group in part for i in group) == list(range(27)),
            "Changed test design")
    return original, bank, [*map(pin, (__file__, CONTROL, pilot.__file__)), *files]


def seed(row):
    state = row["state"]
    x = np.log(np.r_[state["temperature"], state["bottom_temperature"]])
    return x, np.asarray(row["case"]["parameters"]), np.asarray(state["convective_mask"])


def points(config, group):
    lo, hi = map(np.asarray, (config["prior_lower"], config["prior_upper"]))
    for index, row in group:
        _, p, _ = seed(row)
        d = np.array([.4, .3, .2])*np.where(p > .5*(lo+hi), -1., 1.)
        for h in STEPS if index in PROBES else (0.,):
            point = p + h*d
            require(np.all((lo <= point) & (point <= hi)), "Perturbation outside the study box")
            yield index, h, d, point


def run(part, record, checkpoint):
    original, bank, files = inputs()
    report = dict(inputs=files, part=part,
        scope="P7 prior reference points, each using its own archived profile. No rule for selecting among branches.")
    with check.centered.opened(report, checkpoint) as (column, context, nominal):
        require(column.pressure.size == 32 and len(column.ckd) == 8, "Changed column")
        forward = job.blocks.prepare(column, context)
        native = job.host.host_solver(column.solver_arguments, dict(column.solver_options, max_iterations=1,
            max_active_set_iterations=1, valid_temperature=column.temperature_valid),
            context.bind(column.evaluate, column))
        report.update(internal_flux=float(column.internal_flux))
        record("model", report=report)
        with job.model.accepted_coefficient_reader(column, report):
            spectra = pilot.controls.check.shared.prepare(column)
            seen = {}
            for indices in GROUPS[part]:
                group = [(i, bank[i]) for i in indices]
                design = list(points(original["configuration"], group))
                positions = np.asarray([r[-1] for r in design])
                record("batch", indices=indices, points=positions)
                references = {}
                for i, row in group:
                    x, p, mask = seed(row)
                    q, matrix = forward(x, p, derivative=True)
                    references[i] = x, p, q, matrix, mask
                    record("anchor", index=i, q=q, matrix=matrix)
                    checkpoint(f"anchor {i}")

                roots = []
                for i, h, d, point in design:
                    checkpoint(f"solve {i} {h}")
                    result = job.solve(references[i], point, forward, native, report["internal_flux"], checkpoint)
                    record("root", index=i, step=h, direction=d, **result)
                    roots.append(result)
                    if not h:
                        require(np.array_equal(result["native"]["convective_mask"], references[i][-1]),
                                "Changed center branch mask")

                def progress(i, count, seconds):
                    if i == 1 or i%10 == 0 or i == count:
                        checkpoint(f"resolved {i}/{count} {seconds:.3g} s")

                f, j, details = spectra([r["temperature"] for r in roots], positions,
                    [r["temperature_response"] for r in roots], progress)
                record("resolved", points=positions, prediction=f, response=j, diagnostics=details)
                pilot.accept(positions, f, j, details, seen)
                checkpoint(f"measurements {len(seen)}")
    require(all(report[k]["restored"] for k in ("execution_adapter", "merged_continuation_execution",
            "diffgrid_compatibility", "coefficient_compatibility")), "Unrestored controls")
    for item in files:
        verify(item)
    record("complete", report=report, evaluations=len(seen), hmc_ready=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", type=int, choices=range(len(GROUPS)))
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
            run(args.part, record, checkpoint)
        except Exception as error:
            record("failed", error=str(error))
            raise
