"""Request real P7 spectra and responses for three short synthetic NUTS pilots."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import numpyro

import _rce_p7_centered_2026_12_15 as gas
import analyze_rce_p7_shared_2026_12_15 as controls
import likelihood
import nuts
import physical_nuts
import pilot
import recover_rce_p7_2026_12_15 as job
from preflight_rce_wasp18b_p8_opacity_completion import pin, require, verify


FILES = [__file__, controls.__file__, controls.RESULT, nuts.__file__, likelihood.__file__,
         physical_nuts.__file__, pilot.__file__, job.ROOT / "src/exojax/atm/rce_device_implicit.py"]


def experiment():
    verified = controls.verified()
    rows = list(map(json.loads, controls.REFERENCE.read_text().splitlines()))
    meta, measured = rows[0]["report"], rows[4]
    design = pilot.experiment(meta["parameters"], meta["prior_lower"], meta["prior_upper"],
                              measured["prediction"][0], measured["response"][0], meta["sigma"])
    inputs = gas.inputs()
    require(all(item in inputs for item in verified["inputs"]), "Gas control used other profiles")
    return meta, design, [*map(pin, FILES), *inputs]


def batch(settings, bank):
    """Replay each stream from its own key. Keep missing positions distinct."""
    requests = {}
    runs = []
    for i in range(len(settings["seeds"])):
        trace = pilot.advance(settings, bank, i)
        runs.append(trace)
        if trace["status"] == "pending":
            point = tuple(trace["requested"])
            require(point not in bank, "Already supplied this request")
            requests.setdefault(point, []).append(i)
    return runs, requests


def accept(points, prediction, jacobian, details, bank):
    require(details["all_chunk_coefficients_verified"] and details["chunk_count"] == 84
            and details["resolving_power"] == 700. and not np.any(details["splitting_clip_counts"])
            and np.shape(details["near_clip_counts"]) == np.shape(details["splitting_clip_counts"]) == (len(points), 3)
            and np.shape(prediction) == (len(points), 121) and np.shape(jacobian) == (len(points), 121, 3)
            and np.isfinite(prediction).all() and np.isfinite(jacobian).all(), "Unverified P7 spectrum or response")
    for p, f, j in zip(points, prediction, jacobian, strict=True):
        require(tuple(p) not in bank, "Duplicate NUTS request")
        bank[tuple(p)] = np.asarray(f), np.asarray(j)


def run(record, checkpoint):
    meta, settings, inputs = experiment()
    report = dict(inputs=inputs, numpy=np.__version__, numpyro=numpyro.__version__,
                  scope="P7 synthetic pilot. One adaptive transition and two further transitions per start.")
    with gas.opened(report, checkpoint) as (column, context, row):
        require(column.pressure.size == 32 and len(column.ckd) == 8
                and all(meta[k] == report[k] for k in ("parameters", "sigma", "prior_lower", "prior_upper",
                    "observation_sha256", "manifest")), "Changed physical model")
        forward = job.blocks.prepare(column, context)
        native = job.host.host_solver(column.solver_arguments, dict(column.solver_options, max_iterations=1,
            max_active_set_iterations=1, valid_temperature=column.temperature_valid),
            context.bind(column.evaluate, column))
        p = np.array(row["parameters"])
        x = np.log(np.r_[row["state"]["temperature"], row["state"]["bottom_temperature"]])
        mask = np.array(row["state"]["convective_mask"])
        q, jac = forward(x, p, derivative=True)
        seed = (x, p, q, jac, mask)
        report.update(control=job.control(column, row, seed), internal_flux=float(column.internal_flux))
        record("model", report=report, x=x, q=q, matrix=jac, mask=mask, settings=settings)
        checkpoint("root_control")
        bank = {}
        with job.model.accepted_coefficient_reader(column, report):
            spectra = controls.check.shared.prepare(column)
            while True:
                runs, requests = batch(settings, bank)
                if not requests:
                    break
                points = np.asarray(list(requests))
                record("batch", points=points, chains=list(requests.values()), size=len(bank), replay=runs)
                roots = []
                for point in points:
                    checkpoint(f"solve {point.tolist()}")
                    root = job.solve(seed, point, forward, native, report["internal_flux"], checkpoint)
                    record("root", **root)
                    roots.append(root)

                def on_chunk(i, count, seconds):
                    if i == 1 or i%10 == 0 or i == count:
                        checkpoint(f"resolved {i}/{count} {seconds:.3g} s")

                f, j, details = spectra([r["temperature"] for r in roots], points,
                    [r["temperature_response"] for r in roots], on_chunk)
                accept(points, f, j, details, bank)
                record("resolved", points=points, prediction=f, response=j, diagnostics=details)
                checkpoint(f"measured {len(bank)}")
    require(all(report[k]["restored"] for k in ("execution_adapter", "merged_continuation_execution",
            "diffgrid_compatibility", "coefficient_compatibility")), "Unrestored atmosphere")
    for item in inputs:
        verify(item)
    record("complete", runs=runs, report=report, evaluations=len(bank), hmc_ready=False)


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
