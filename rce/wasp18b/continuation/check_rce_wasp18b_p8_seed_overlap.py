"""Check interior roots and both seeds at six nearest-seed boundaries.

Use the unchanged P7 box, native convergence criteria, and six-stage host
policy. Every attempt starts from a saved root; failures are never resampled.
These bounded checks do not evaluate resolved spectra or certify HMC readiness.
"""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from _rce_wasp18b_p8_check import execute, prepared
from _rce_wasp18b_p8_model import BANK_INPUTS, FIELDS, root_bank
from diagnose_rce_wasp18b_p8_initialization import ROOT, require


RANDOM_SEED = 20261015
INTERIOR_COUNT = 12
BOUNDARY_OFFSET = 1e-4
TEMPERATURE_AGREEMENT_K = 0.05


def nearest(parameters, coordinates, lower, upper):
    """Match the frozen host model's normalized, stable two-seed ordering."""
    distance = np.sum(((coordinates - parameters) / (upper - lower)) ** 2, axis=1)
    return np.argsort(distance, kind="stable")[:2]


def make_design(mode, coordinates, lower, upper):
    """Fix the entire design before solving, independently of batch selection."""
    width = upper - lower
    if mode == "prior":
        rng = np.random.default_rng(RANDOM_SEED)
        unit = np.column_stack([(rng.permutation(INTERIOR_COUNT)
                                 + rng.random(INTERIOR_COUNT)) / INTERIOR_COUNT
                                for _ in range(3)])
        return [dict(name=f"interior_{i:02d}", points=[dict(
            name=f"interior_{i:02d}", parameters=p.tolist())])
                for i, p in enumerate(lower + width * unit)]

    levels = [np.unique(coordinates[:, axis]) for axis in range(3)]
    require(all(len(values) == 3 for values in levels), "Expected the original grid")
    # The cold metal and C/O faces include the previously difficult region.
    templates = [(.0, .30, np.log(.12)), (.0, .30, np.log(.12)),
                 (-.15, .0, np.log(.13)), (.15, .0, np.log(.4)),
                 (.2, .55, .0), (-.2, .75, .0)]
    cases = []
    for index, template in enumerate(templates):
        axis, interval = divmod(index, 2)
        center = np.asarray(template)
        center[axis] = np.mean(levels[axis][interval:interval + 2])
        name = f"switch_{axis}_{interval}"
        pair = set(nearest(center, coordinates, lower, upper))
        points = []
        for side in (-1, 0, 1):
            p = center.copy()
            p[axis] += side * BOUNDARY_OFFSET * width[axis]
            order = nearest(p, coordinates, lower, upper)
            require(np.all((p > lower) & (p < upper)) and set(order) == pair,
                    "Boundary probe left the box or the selected face")
            points.append(dict(name=f"{name}/{side:+d}", parameters=p.tolist(), side=side))
        require(nearest(points[0]["parameters"], coordinates, lower, upper)[0]
                != nearest(points[2]["parameters"], coordinates, lower, upper)[0],
                "The first seed must change across the boundary")
        cases.append(dict(name=name, axis=axis, interval=interval, points=points))
    return cases


def nodes(state):
    return np.r_[state["temperature"], state["bottom_temperature"]]


def classify(attempts):
    """Distinguish policy success from agreement of two independently valid roots."""
    selected = next((i for i, row in enumerate(attempts)
                     if row["state"]["converged"] and row["state"]["status"] == 0), None)
    result = dict(selected_attempt=selected,
                  policy_passed=selected is not None and attempts[selected]["strict_root"],
                  overlap="not_checked")
    if len(attempts) == 2:
        if not all(row["strict_root"] for row in attempts):
            result["overlap"] = "unresolved_seed_failure"
        else:
            a, b = (row["state"] for row in attempts)
            difference = float(np.max(np.abs(nodes(a) - nodes(b))))
            equal_mask = a["convective_mask"] == b["convective_mask"]
            result.update(max_temperature_difference_K=difference,
                          convective_masks_equal=equal_mask,
                          overlap="agree" if equal_mask and difference <= TEMPERATURE_AGREEMENT_K
                          else "disagree")
    return result


def summarize(rows):
    complete = [row for row in rows if "policy_passed" in row]
    return dict(completed_points=len(complete),
                policy_passed=sum(row["policy_passed"] for row in complete),
                failed_points=[row["name"] for row in complete if not row["policy_passed"]],
                fallback_points=[row["name"] for row in complete if row["selected_attempt"] == 1],
                overlap_agree=sum(row["overlap"] == "agree" for row in complete),
                overlap_unresolved=[row["name"] for row in complete
                                    if row["overlap"] == "unresolved_seed_failure"],
                overlap_disagree=[row["name"] for row in complete if row["overlap"] == "disagree"])


def run(args, report, save):
    started = perf_counter()
    report.update(mode=args.mode, random_seed=RANDOM_SEED, hmc_ready=False,
                  resolved_spectra_evaluated=False, maximum_seconds=args.max_seconds,
                  boundary_offset_prior_width=BOUNDARY_OFFSET,
                  temperature_agreement_K=TEMPERATURE_AGREEMENT_K,
                  scope="Finite root and seed-overlap checks; failures do not exclude prior volume.")
    with prepared(report) as (column, context, original):
        import jax
        import jax.numpy as jnp
        from _rce_wasp18b_branches import temperature_margins
        from _rce_wasp18b_continuation import PreparedMaskContinuation
        from rce_wasp18b_final8_prior import audit_returned
        from rce_wasp18b_validation import serializable

        bank = root_bank(original)
        coordinates = np.asarray([row["case"]["parameters"] for row in bank])
        lower, upper = (np.asarray(original["configuration"][key])
                        for key in ("prior_lower", "prior_upper"))
        design = make_design(args.mode, coordinates, lower, upper)
        stop = len(design) if args.stop is None else args.stop
        require(0 <= args.start < stop <= len(design), "Invalid design slice")
        selected_cases = design[args.start:stop]
        report.update(design=design, selected_cases=[case["name"] for case in selected_cases],
                      prior_lower=lower.tolist(), prior_upper=upper.tolist(),
                      sampling="Latin hypercube, uniform in the three original coordinates"
                      if args.mode == "prior" else "Six fixed face locations, center and both sides")
        save()
        solver = PreparedMaskContinuation(column, jnp.asarray(coordinates[0]), max_stages=6)
        entropy = jax.jit(column.entropy)
        depth, flux = context.bind(column.optical_depth, column), context.bind(column.fluxes, column)
        report.update(status="running", solve_compile_seconds=solver.compile_seconds,
                      solver_options=serializable(solver.solver_options), maximum_stages=6)

        def checkpoint():
            report["summary"] = summarize(report["runs"])
            save()
            if perf_counter() - started >= args.max_seconds:
                raise TimeoutError("Stage or audit checkpoint reached the wall-time budget")

        try:
            for case in selected_cases:
                for point in case["points"]:
                    checkpoint()
                    p = jnp.asarray(point["parameters"])
                    order = nearest(np.asarray(p), coordinates, lower, upper)
                    row = dict(point, case=case["name"], attempts=[],
                               ordered_seeds=[bank[i]["case"]["name"] for i in order])
                    report["runs"].append(row)
                    for i in order:
                        seed = bank[i]
                        solver.initial_state = tuple(jnp.asarray(seed["state"][field]) for field in FIELDS)
                        attempt = dict(seed_case=seed["case"]["name"], stages=[])
                        row["attempts"].append(attempt)
                        report["current_point"] = point["name"]

                        def on_stage(stage):
                            attempt["stages"].append(serializable(stage))
                            print(f"{point['name']} seed={attempt['seed_case']} stage={stage['index']} "
                                  f"{stage['status_name']} residual="
                                  f"{np.max(np.abs(stage['state']['scaled_residual'])):.9g}", flush=True)
                            checkpoint()

                        returned = solver.run(p, on_stage=on_stage)
                        state = returned.state
                        audit = serializable(audit_returned(column, state, p, original["domains"],
                                                            entropy, depth, flux))
                        net = np.asarray(audit.get("broadband_flux", {}).get("net", [np.nan]))
                        strict = bool(state.converged and int(state.status) == 0
                            and audit["finite_valid_returned_state"]
                            and np.allclose(net, state.radiative_flux, rtol=1e-9, atol=1e-3)
                            and np.max(np.abs(net + state.convective_flux - column.internal_flux))
                            <= solver.solver_options["flux_atol"])
                        attempt.update(state=serializable(state._asdict()), audit=audit,
                                       stop_reason=returned.stop_reason, strict_root=strict)
                        if strict:
                            margin = np.where(state.convective_mask,
                                np.asarray(state.convective_flux)[1:] / solver.solver_options["flux_atol"],
                                -np.asarray(state.stability_residual) / solver.solver_options["stability_atol"])
                            attempt.update(temperature_margins=temperature_margins(column, nodes(attempt["state"])),
                                           minimum_complementarity_margin=float(np.min(margin)))
                        save()
                        if args.mode == "prior" and bool(state.converged) and int(state.status) == 0:
                            break
                        checkpoint()
                    row.update(classify(row["attempts"]))
                    checkpoint()
        except TimeoutError as error:
            report.update(status="time_budget", error=str(error), passed=False)
            return
        report.update(status="complete", current_point=None, summary=summarize(report["runs"]),
                      passed=all(row["policy_passed"] and
                                 (args.mode == "prior" or row["overlap"] == "agree")
                                 for row in report["runs"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=("prior", "switch"), required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--max-seconds", type=float, default=1500)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(0 < args.max_seconds <= 1500, "Use a bounded GPU job")
    sources = [
        "continuation/_rce_wasp18b_p8_model.py",
        "continuation/diagnose_rce_wasp18b_p8_initialization.py",
        "continuation/diagnose_rce_wasp18b_p8_fallback.py",
        "results/rce_wasp18b_final8_prior.py",
        "results/rce_wasp18b_final8_prior_diagnostic.json",
        "results/rce_wasp18b_p7_acceptance.json",
    ]
    execute(args, "exojax.p8-seed-overlap/1", run,
            [__file__, *BANK_INPUTS, *[ROOT / name for name in sources],
             ROOT / "examples/_rce_wasp18b_continuation.py",
             ROOT / "examples/_rce_wasp18b_branches.py"])
