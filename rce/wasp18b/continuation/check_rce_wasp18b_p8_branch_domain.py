"""Expand the two local branches using independent, fixed anchor paths.

Compare one- and two-segment paths and repeated targets after other calls.
These finite probes do not certify a continuous box, physical stability,
global branch support, or HMC readiness.
"""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from _rce_wasp18b_p8_check import execute, prepared
from diagnose_rce_wasp18b_p8_fallback import verify_historical_inputs
from diagnose_rce_wasp18b_p8_initialization import ROOT, read, require


SOURCE = ROOT / "results/rce_wasp18b_p8_branch_derivatives.json"
DIRECTIONS = np.r_[np.eye(3), -np.eye(3), [[1., -1., 1.], [-1., 1., -1.]]]


def compare(left, right):
    """Require two accepted target evaluations before comparing endpoints."""
    if not (left["target_reached"] and right["target_reached"]):
        return dict(passed=False, reason="unresolved_target")
    a, b = left["state"], right["state"]
    delta = float(np.max(np.abs(np.r_[a["temperature"], a["bottom_temperature"]]
                                - np.r_[b["temperature"], b["bottom_temperature"]])))
    same_mask = a["convective_mask"] == b["convective_mask"]
    return dict(max_temperature_difference_K=delta, same_mask=same_mask,
                passed=bool(delta <= .05 and same_mask))


def run(args, report, save):
    started = perf_counter()
    source = read(SOURCE)
    require(source["schema_version"] == "exojax.p8-branch-derivatives/1"
            and source["status"] == "complete" and source["passed"], "Unchecked branch anchors")
    verify_historical_inputs(source["inputs"])
    require(source["execution_adapter"]["restored"] and source["diffgrid_compatibility"]["restored"],
            "Unrestored source adapter")
    report["inputs"].extend(source["inputs"])
    report.update(hmc_ready=False, maximum_seconds=args.max_seconds, radius_over_prior_width=args.radius,
        anchor_parameters=source["parameters"], directions=DIRECTIONS.tolist(), controls=[], repeats=[],
        endpoint_temperature_tolerance_K=.05, path_segments=[1, 2],
        limitations=["Finite path checks do not certify a continuous parameter box or global branch identity.",
            "Tracking guards are numerical safeguards, not physical support or prior boundaries.",
            "A failed evaluation does not imply an absent branch.",
            "Grid refinement, thermal stability, runtime smoothness, and HMC remain untested here."])

    def checkpoint():
        save()
        if perf_counter()-started >= args.max_seconds:
            raise TimeoutError("Branch domain checkpoint reached the wall-time budget")

    try:
        with prepared(report) as (column, context, original):
            from _rce_wasp18b_p8_branch_model import PreparedBranchModel
            from rce_wasp18b_validation import serializable

            models, solver = [], None
            for anchor in source["runs"]:
                model = PreparedBranchModel(column, context, original, source, anchor["branch"], solver=solver)
                solver = model.solver
                models.append(model)
            center = np.asarray(source["parameters"])
            width = models[0].upper-models[0].lower
            targets = center + args.radius*DIRECTIONS*width
            require(np.all(targets >= models[0].lower) and np.all(targets <= models[0].upper),
                    "Probe design leaves the unchanged prior; do not clip it")
            report.update(status="running", target_parameters=targets.tolist(),
                prior_lower=models[0].lower.tolist(), prior_upper=models[0].upper.tolist(),
                anchor_separation_K=models[0].anchor_separation_K,
                anchor_radius_K=models[0].anchor_radius_K, step_radius_K=models[0].step_radius_K,
                solve_compile_seconds=solver.compile_seconds, solver_options=serializable(solver.solver_options))
            checkpoint()

            def evaluate(model, target, segments, record):
                record.update(branch=model.branch, target_reached=False)
                try:
                    model.solve(target, record, checkpoint, segments=segments)
                except FloatingPointError as error:
                    record["error"] = str(error)
                print(f"branch={model.branch} p={target.tolist()} segments={segments} "
                      f"reached={record['target_reached']} seconds={record.get('seconds', 0):.1f}", flush=True)
                checkpoint()

            for model in models:
                row = dict(branch=model.branch)
                report["controls"].append(row)
                evaluate(model, center, 1, row)
                row["reproduction"] = compare(row, dict(target_reached=True,
                    state=next(r for r in source["runs"] if r["branch"] == model.branch)["state"]))
                require(row["reproduction"]["passed"], "Central anchor does not reproduce")
            for index, target in enumerate(targets):
                point = dict(index=index, parameters=target.tolist(), branches=[])
                report["runs"].append(point)
                for model in models:
                    branch = dict(branch=model.branch, evaluations=[])
                    point["branches"].append(branch)
                    for segments in (1, 2):
                        record = {}
                        branch["evaluations"].append(record)
                        evaluate(model, target, segments, record)
                    branch["refinement"] = compare(*branch["evaluations"])
                accepted = [b["evaluations"][1] for b in point["branches"]]
                point["two_distinct_roots"] = bool(all(r["target_reached"] for r in accepted)
                    and compare(*accepted).get("max_temperature_difference_K", 0) > .1)
                point["passed"] = bool(point["two_distinct_roots"]
                    and all(b["refinement"]["passed"] for b in point["branches"]))
                checkpoint()
            for model in reversed(models):
                row = dict(branch=model.branch, target_index=0)
                report["repeats"].append(row)
                evaluate(model, targets[0], 2, row)
                first = next(b for b in report["runs"][0]["branches"] if b["branch"] == model.branch)["evaluations"][1]
                row["comparison"] = compare(first, row)
                row["identical_state"] = bool(first["target_reached"] and row["target_reached"]
                                               and first["state"] == row["state"])
                checkpoint()
            report.update(status="complete", passed=bool(len(report["runs"]) == len(targets)
                and all(r["passed"] for r in report["runs"])
                and all(r["identical_state"] for r in report["repeats"])))
    except TimeoutError as error:
        report.update(status="time_budget", passed=False, error=str(error))
    finally:
        report["elapsed_seconds"] = perf_counter()-started


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--radius", type=float, default=.02)
    parser.add_argument("--max-seconds", type=float, default=1500)
    args = parser.parse_args()
    require(0 < args.radius <= .04 and 0 < args.max_seconds <= 1500, "Use bounded local probes")
    execute(args, "exojax.p8-branch-domain/1", run, [__file__, SOURCE,
        ROOT / "continuation/_rce_wasp18b_p8_branch_model.py", ROOT / "continuation/_rce_wasp18b_p8_model.py",
        ROOT / "examples/_rce_wasp18b_sensitivity.py", ROOT / "examples/_rce_wasp18b_deferred_mask.py",
        ROOT / "examples/_rce_wasp18b_continuation.py"])
