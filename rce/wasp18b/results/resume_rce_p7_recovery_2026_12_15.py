"""Continue all six fixed P7 fits after reproducing the stalled gas row."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import scipy

import analyze_rce_p7_shared_2026_12_15 as verified
import run_rce_p7_pilot_2026_12_15 as pilot
from preflight_rce_wasp18b_p8_opacity_completion import pin, require, verify


job = pilot.job
gas = pilot.gas
FILES = [__file__, pilot.__file__]


def original():
    inputs = gas.inputs()
    evidence = verified.verified()
    require(all(item in inputs for item in evidence["inputs"]), "Different shared calibration")
    rows = list(map(json.loads, verified.check.SOURCE.read_text().splitlines()))
    report = rows[0]["report"]
    bank = {}
    for index in (4, 9):
        item = rows[index]
        pilot.accept(item["points"], item["prediction"], item["response"], item["diagnostics"], bank)
    requests, _ = job.fit_round(report, bank)
    require(len(rows) == 14 and rows[-1]["event"] == "failed"
            and rows[-1]["error"] == "Invalid chemical equilibrium" and len(bank) == 4
            and np.array_equal(requests, rows[10]["points"]), "Changed recovery prefix")
    return rows, bank, [*map(pin, FILES), *inputs]


def run(record, checkpoint):
    old, bank, inputs = original()
    report = dict(inputs=inputs, scipy=scipy.__version__, numpy=np.__version__,
                  scope="P7 recovery with a centered gas retry. Reuse four completed measurements only.")
    with gas.opened(report, checkpoint) as (column, context, row):
        require(column.pressure.size == 32 and len(column.ckd) == 8 and all(
            report[k] == old[0]["report"][k] for k in ("manifest", "observation_sha256", "parameters",
                "prior_lower", "prior_upper", "sigma")), "Changed physical setup")
        forward = job.blocks.prepare(column, context)
        native = job.host.host_solver(column.solver_arguments, dict(column.solver_options, max_iterations=1,
            max_active_set_iterations=1, valid_temperature=column.temperature_valid),
            context.bind(column.evaluate, column))
        p = np.asarray(row["parameters"])
        x = np.log(np.r_[row["state"]["temperature"], row["state"]["bottom_temperature"]])
        mask = np.asarray(row["state"]["convective_mask"])
        q, jac = forward(x, p, derivative=True)
        seed = (x, p, q, jac, mask)
        report.update(control=job.control(column, row, seed), internal_flux=float(column.internal_flux))
        require(np.array_equal(x, old[0]["x"]) and np.array_equal(mask, old[0]["mask"])
                and np.max(abs(q-old[0]["q"])) < .001, "Changed nominal equilibrium")
        np.testing.assert_allclose(jac, old[0]["matrix"], rtol=1.e-9, atol=.001)
        record("model", report=report, x=x, q=q, matrix=jac, mask=mask, reused=len(bank))
        checkpoint("root_control")
        with job.model.accepted_coefficient_reader(column, report):
            spectra = verified.check.shared.prepare(column)
            while True:
                points, results = job.fit_round(report, bank)
                if not points:
                    break
                record("batch", points=points, size=len(bank))
                roots = []
                for point in points:
                    checkpoint(f"solve {point.tolist()}")
                    root = job.solve(seed, point, forward, native, report["internal_flux"], checkpoint)
                    record("root", **root)
                    roots.append(root)
                if len(bank) == 4:
                    # The two temperature-only records before the stall are
                    # controls. Neither was available to the fitting routine.
                    for before, current in zip(old[11:13], roots[:2], strict=True):
                        np.testing.assert_allclose(before["temperature"], current["temperature"], atol=1.e-6, rtol=0.)
                        np.testing.assert_allclose(before["temperature_response"], current["temperature_response"],
                                                   atol=.005, rtol=.005)

                def on_chunk(i, count, seconds):
                    if i == 1 or i%10 == 0 or i == count:
                        checkpoint(f"resolved {i}/{count} {seconds:.3g} s")

                f, j, details = spectra([r["temperature"] for r in roots], points,
                    [r["temperature_response"] for r in roots], on_chunk)
                pilot.accept(points, f, j, details, bank)
                record("resolved", points=points, prediction=f, response=j, diagnostics=details)
                checkpoint(f"measurements {len(bank)}")
    require(all(report[k]["restored"] for k in ("execution_adapter", "merged_continuation_execution",
            "diffgrid_compatibility", "coefficient_compatibility")), "Unrestored P7 adapter")
    for item in inputs:
        verify(item)
    record("complete", fits=results, report=report, passed=all(r["passed"] for r in results),
           evaluations=len(bank), hmc_ready=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    start = monotonic()
    with args.output.open("x") as stream:
        def checkpoint(stage):
            print(round(monotonic()-start, 2), stage, flush=True)

        def record(event, **fields):
            print(json.dumps(job.serializable(dict(event=event, elapsed_s=monotonic()-start, **fields)),
                             allow_nan=False), file=stream, flush=True)

        try:
            run(record, checkpoint)
        except Exception as error:
            record("failed", error=str(error))
            raise
