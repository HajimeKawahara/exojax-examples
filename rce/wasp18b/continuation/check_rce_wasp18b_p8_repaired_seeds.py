"""Revalidate the original 30-point design through the repaired host model."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from _rce_wasp18b_p8_check import execute, prepared
from _rce_wasp18b_p8_model import BANK_INPUTS, FIELDS
from _rce_wasp18b_p8_repaired_model import PreparedThermalPreflightModel
from _rce_wasp18b_p8_repair_replay import CheckedReplay, SCHEMA
from check_rce_wasp18b_p8_seed_overlap import classify, make_design, nearest, nodes, summarize
from diagnose_rce_wasp18b_p8_fallback import verify_historical_inputs
from diagnose_rce_wasp18b_p8_initialization import ROOT, pin, read, require


BASELINE = ROOT / "results/rce_wasp18b_p8_seed_overlap_summary.json"


def baseline_points():
    summary = read(BASELINE)
    verify_historical_inputs(summary["inputs"])
    points, paths = {}, []
    for execution in summary["execution"]:
        entry = execution["input"]
        require(pin(entry["path"]) == entry, "Baseline report changed")
        saved = read(entry["path"])
        verify_historical_inputs(saved["inputs"])
        paths.append(Path(entry["path"]))
        for point in saved["runs"]:
            if "policy_passed" in point:
                require(point["name"] not in points, "Duplicate baseline point")
                points[point["name"]] = point
    require(len(points) == 30, "Require all original finite probes")
    return points, paths


def final_state(attempt):
    completed = [row["state"] for row in attempt.get("repairs", []) if "state" in row]
    return completed[-1] if completed else attempt["stages"][-1]["state"]


def selected_attempt(row, solved):
    if not solved:
        return None
    if "repair_seed_case" in row:
        return next(i for i, attempt in enumerate(row["attempts"])
                    if attempt["seed_case"] == row["repair_seed_case"])
    return next(i for i, attempt in enumerate(row["attempts"])
                if attempt["stages"][-1]["state"]["converged"]
                and attempt["stages"][-1]["state"]["status"] == 0)


def run(args, report, save):
    started = perf_counter()
    baseline, paths = baseline_points()
    report["inputs"].extend(pin(path) for path in paths)
    report.update(mode=args.mode, hmc_ready=False, resolved_spectra_evaluated=False,
        maximum_seconds=args.max_seconds, maximum_stages=6, maximum_evaluations=70,
        maximum_repair_phases=2, temperature_agreement_K=.05,
        policy="Original two direct seeds, then bounded same-parameter thermal recovery.",
        scope="Unchanged finite design and acceptance criteria; independent audits are recomputed.")
    with prepared(report) as (column, context, original):
        import jax
        import jax.numpy as jnp
        from exojax.atm.rce_device import DeviceRceResult
        from rce_wasp18b_final8_prior import audit_returned
        from rce_wasp18b_validation import serializable

        model = PreparedThermalPreflightModel(column, context, original)
        replay = CheckedReplay([*paths, *args.resume], original, report)
        replay.wrap_native(model.solver)
        replay.wrap_native(model.repair_solver)
        replay.wrap_thermal(model.thermal)
        design = make_design(args.mode, model.coordinates, model.lower, model.upper)
        stop = len(design) if args.stop is None else args.stop
        require(0 <= args.start < stop <= len(design), "Invalid fixed-design slice")
        report.update(design=design, selected_cases=[case["name"] for case in design[args.start:stop]],
            prior_lower=model.lower.tolist(), prior_upper=model.upper.tolist(),
            solver_options=serializable(model.solver.solver_options),
            solve_compile_seconds=model.solver.compile_seconds, status="running")
        entropy = jax.jit(column.entropy)
        depth, flux = context.bind(column.optical_depth, column), context.bind(column.fluxes, column)

        def checkpoint():
            report["summary"] = summarize(report["runs"])
            save()
            if perf_counter() - started >= args.max_seconds:
                raise TimeoutError("Repair, native-stage or audit checkpoint reached the wall-time budget")

        try:
            for case in design[args.start:stop]:
                for point in case["points"]:
                    require(point["parameters"] == baseline[point["name"]]["parameters"], "Probe changed")
                    row = dict(point, case=case["name"])
                    report["runs"].append(row)
                    report["current_point"] = point["name"]
                    p = jnp.asarray(point["parameters"])
                    order = nearest(np.asarray(p), model.coordinates, model.lower, model.upper)
                    row["ordered_seeds"] = [model.bank[i]["case"]["name"] for i in order]
                    checkpoint()
                    try:
                        returned = model.solve(p, row, checkpoint)
                    except FloatingPointError as error:
                        returned = None
                        row["policy_error"] = str(error)
                    selected = selected_attempt(row, returned is not None)
                    # The actual forward policy can stop after its first direct
                    # success. Boundary diagnostics additionally exercise both seeds.
                    if args.mode == "switch" and len(row["attempts"]) == 1:
                        seed = model.bank[order[1]]
                        model.solver.initial_state = tuple(jnp.asarray(seed["state"][field]) for field in FIELDS)
                        attempt = dict(seed_case=seed["case"]["name"], stages=[])
                        row["attempts"].append(attempt)

                        def on_stage(stage):
                            attempt["stages"].append(serializable(stage))
                            checkpoint()

                        other = model.solver.run(p, on_stage=on_stage)
                        attempt["stop_reason"] = other.stop_reason
                    for attempt in row["attempts"]:
                        direct = attempt["stages"][-1]["state"]
                        if (args.mode == "switch" and not direct["converged"]
                                and "repairs" not in attempt):
                            model.repair_attempt(p, attempt, checkpoint)
                        state = final_state(attempt)
                        finite = all(v is not None and np.all(np.isfinite(np.asarray(v, dtype=float)))
                                     for v in state.values())
                        if finite:
                            native = DeviceRceResult(**{k: jnp.asarray(v) for k, v in state.items()})
                            checked = serializable(audit_returned(column, native, p, original["domains"],
                                                                 entropy, depth, flux))
                            net = np.asarray(checked.get("broadband_flux", {}).get("net", [np.nan]))
                            strict = bool(native.converged and int(native.status) == 0
                                and checked["finite_valid_returned_state"]
                                and np.allclose(net, native.radiative_flux, rtol=1e-9, atol=1e-3)
                                and np.max(np.abs(net + native.convective_flux - column.internal_flux)) <= .1)
                        else:
                            checked, strict = dict(finite_valid_returned_state=False), False
                        attempt.update(state=state, audit=checked, strict_root=strict)
                        checkpoint()
                    comparison = classify(row["attempts"])
                    row.update(comparison, selected_attempt=selected,
                               policy_passed=selected is not None and row["attempts"][selected]["strict_root"])
                    if returned is not None:
                        chosen = row["attempts"][selected]["state"]
                        require(np.array_equal(nodes(chosen), np.r_[returned.temperature, returned.bottom_temperature])
                                and np.array_equal(chosen["convective_mask"], returned.convective_mask),
                                "Diagnostic selection differs from the actual model")
                    old = baseline[point["name"]]
                    if old["policy_passed"] and row["policy_passed"]:
                        before, after = old["attempts"][old["selected_attempt"]]["state"], row["attempts"][selected]["state"]
                        row["baseline_comparison"] = dict(
                            max_temperature_difference_K=float(np.max(np.abs(nodes(before) - nodes(after)))),
                            convective_masks_equal=before["convective_mask"] == after["convective_mask"])
                    print(f"{point['name']} policy={row['policy_passed']} overlap={row['overlap']}", flush=True)
                    checkpoint()
        except TimeoutError as error:
            report.update(status="time_budget", passed=False, error=str(error))
            return
        report.update(status="complete", current_point=None,
            passed=all(row["policy_passed"] and (args.mode == "prior" or row["overlap"] == "agree")
                       for row in report["runs"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=("prior", "switch"), required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--resume", type=Path, nargs="*", default=[])
    parser.add_argument("--max-seconds", type=float, default=1200)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(0 < args.max_seconds <= 1500, "Use a bounded GPU job")
    execute(args, SCHEMA, run, [__file__, BASELINE, *BANK_INPUTS, *args.resume,
        ROOT / "continuation/_rce_wasp18b_p8_model.py", ROOT / "continuation/_rce_wasp18b_p8_repaired_model.py",
        ROOT / "continuation/_rce_wasp18b_p8_repair_replay.py", ROOT / "continuation/_rce_wasp18b_p8_thermal.py",
        ROOT / "continuation/_rce_wasp18b_p8_constrained_relaxation.py",
        ROOT / "continuation/diagnose_rce_wasp18b_p8_relaxation.py", ROOT / "continuation/diagnose_rce_wasp18b_p8_merit.py",
        ROOT / "continuation/check_rce_wasp18b_p8_seed_overlap.py",
        ROOT / "examples/_rce_wasp18b_deferred_mask.py", ROOT / "examples/_rce_wasp18b_continuation.py"])
