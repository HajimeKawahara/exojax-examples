"""Repeat the failed prior-11 start and change only its correction matrix.

The first seven roots and spectra preceded the failure. Retain the original
records, verify the two seeds again, check a fresh nominal repeat and measure
all seven spectra and derivatives again with one pass through the tables.
"""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

import check_rce_p7_damped_2026_12_15 as first
from check_rce_p7_damped_2026_12_15 import ROOT, job, pin, require, run, verify


OLD = ROOT/"results/rce_p7_candidate_2026_12_15_inside.jsonl"
LOG = OLD.with_suffix(".log")
DIGESTS = ("84cec217a70242f0e90bf2a519a685f270834a2da61e18368dbb94d24390b3d8",
           "64ea3522ddf44947ae650b71d5ece88d17065a67fa2cdbef66ba0d103ac473ce")
ERROR = "Invalid P7 inputs"


def original():
    for path, expected in zip((OLD, LOG), DIGESTS):
        require(pin(path)["sha256"] == expected, "Changed initial failure")
    rows = first.rows(OLD)
    require(len(rows) == 19 and rows[17]["event"] == "anchor" and rows[17]["index"] == 11
            and rows[-1]["event"] == "failed" and rows[-1]["error"] == ERROR, "Wrong failure")
    return rows


def fresh(seed, p, evaluate, checkpoint):
    """Use the original first trial, then refresh the physical matrix at every point."""
    x0, p0, q0, j0, mask = seed
    n = len(x0)
    dx, mask = job.branch.active_step(q0+j0[:, n:]@(p-p0), j0[:, :n], mask)
    x = x0+dx
    for i in range(20):
        t = np.exp(x)
        q, j = evaluate(x, p, derivative=True)
        dx, mask = job.branch.active_step(q, j[:, :n], mask)
        error = float(np.max(abs(t*dx)))
        flux = float(np.max(abs(q[:n][np.r_[True, ~mask]])))
        stability = np.max(np.where(mask, abs(q[n:]), q[n:]), initial=0.)
        checkpoint(f"newton {i} {error:.4g} K {flux:.4g} cgs")
        done = flux <= .001 and stability <= 1.e-9 and error <= 2.e-8
        factor = max(1., float(np.max(abs(dx))/.04))
        while not np.all((np.log(1500.) <= x+dx/factor) & (x+dx/factor <= np.log(4500.))):
            factor *= 2.
            require(factor < 2.**24, "Temperature boundary")
        yield dict(x=x, q=q, mask=mask, derivative=True, jacobian=j, error_K=error,
                   fraction=1./factor, done=bool(done))
        if done:
            return
        x = x+dx/factor
    raise ValueError("Unresolved alternative start")


def repeat_failure(seed, p, forward, native, internal, checkpoint, record):
    failed = []

    def measured(x, point, *, derivative):
        trial = dict(x=x, derivative=derivative)
        failed.append(trial)
        q, j = forward(x, point, derivative=derivative)
        trial.update(q=q)
        return q, j

    try:
        job.solve(seed, p, measured, native, internal, checkpoint)
    except ValueError as exc:
        require(str(exc) == ERROR and len(failed) == 7 and "q" not in failed[-1]
                and np.any((failed[-1]["x"] < np.log(1500.)) | (failed[-1]["x"] > np.log(4500.))),
                "Different failed trajectory")
        record("reproduced", attempts=failed, error=ERROR, prior=[pin(OLD), pin(LOG)])
    else:
        raise ValueError("Did not reproduce the lost domain")


def trial(record, checkpoint):
    rows = original()
    meta, _, anchors, files, _ = run.inputs()
    report = dict(inputs=files, retry=pin(__file__),
                  scope="Same prior-11 initialization with a current matrix and a bounded step.")
    center = rows[9]
    p = np.array(center["parameters"])
    require(rows[0]["initialization"] == first.rule() and rows[0]["report"]["inputs"] == files,
            "Changed measured prefix")
    with run.pilot.gas.opened(report, checkpoint) as (column, context, nominal):
        internal = float(column.internal_flux)
        report.update(internal_flux=internal)
        forward = job.blocks.prepare(column, context)
        native = job.host.host_solver(column.solver_arguments, dict(column.solver_options, max_iterations=1,
            max_active_set_iterations=1, valid_temperature=column.temperature_valid),
            context.bind(column.evaluate, column))
        # The runtime records bound functions in order. Compare only after
        # constructing both bindings at the same point as the original.
        for key in ("runtime", "sigma", "observation_sha256", "internal_flux",
                    "manifest", "prior_lower", "prior_upper", "parameters"):
            require(meta[key] == job.serializable(report[key]), "Changed atmosphere field "+key)
        seeds = {}
        for i, ref in ((11, rows[17]), (0, rows[2])):
            x, u, mask = run.bank.seed(anchors[i])
            q, matrix = forward(x, u, derivative=True)
            require(np.array_equal(ref["q"], q) and np.array_equal(ref["matrix"], matrix), "Changed seed")
            seeds[i] = x, u, q, matrix, mask
            record("rechecked", index=i, q=q, matrix=matrix)
            checkpoint(f"rechecked {i}")
        repeat_failure(seeds[11], p, forward, native, internal, checkpoint, record)
        path = []
        for step in fresh(seeds[11], p, forward, checkpoint):
            path.append(step)
            record("newton", step=step)
        last = path[-1]
        target = (last["x"], p, last["q"], last["jacobian"], last["mask"])
        alt = job.solve(target, p, forward, native, internal, checkpoint)
        alt["path"] = path+alt["path"]
        record("root", index=11, role="alternative", **alt)
        check = job.solve(seeds[0], p, forward, native, internal, checkpoint)
        record("root", index=0, role="repeat", **check)
        require(first.audit.comparison(job.serializable(check), center, exact=True)["passed"], "Different nominal repeat")
        roots = [r for r in rows if r["event"] == "root"]
        roots[2] = check
        with job.model.accepted_coefficient_reader(column, report):
            spectra = run.pilot.controls.check.shared.prepare(column)
            points = np.array([r["parameters"] for r in roots])
            f, j, details = spectra([r["temperature"] for r in roots], points,
                [r["temperature_response"] for r in roots],
                lambda i, n, s: checkpoint(f"repeat {i}/{n} {s:.3g} s") if i%10 == 0 or i in (1,n) else None)
            run.pilot.accept(points, f, j, details, {})
            record("repeat_spectra", points=points, prediction=f, response=j, diagnostics=details)
    for item in files:
        verify(item)
    require(report["coefficient_compatibility"]["reads"] == 84*8 and all(report[k]["restored"] for k in
        ("execution_adapter", "merged_continuation_execution", "diffgrid_compatibility", "coefficient_compatibility")),
        "Incomplete retry")
    record("complete", report=report, initialization=first.rule(), hmc_ready=False)


def measure(path):
    start = monotonic()
    with path.open("x") as stream:
        def checkpoint(stage):
            elapsed = monotonic()-start
            print(round(elapsed, 2), stage, flush=True)
            require(elapsed < 18000., "Retry time budget")

        def record(event, **fields):
            row = dict(event=event, elapsed_s=monotonic()-start, **fields)
            print(json.dumps(job.serializable(row), allow_nan=False), file=stream, flush=True)

        for item in original()[:-1]:
            print(json.dumps(item, allow_nan=False), file=stream, flush=True)
        try:
            trial(record, checkpoint)
        except Exception as exc:
            record("failed", error=str(exc))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    measure(parser.parse_args().path)
