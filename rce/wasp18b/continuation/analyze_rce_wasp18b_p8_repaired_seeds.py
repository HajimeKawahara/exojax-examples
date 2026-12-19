"""Consolidate the unchanged finite design after bounded thermal recovery."""

import argparse
from pathlib import Path

import numpy as np

from _rce_wasp18b_p8_check import execute
from _rce_wasp18b_p8_model import root_bank
from _rce_wasp18b_p8_repair_replay import SCHEMA
from check_rce_wasp18b_p8_repaired_seeds import BASELINE, baseline_points, final_state
from check_rce_wasp18b_p8_seed_overlap import classify, make_design, nearest, nodes, summarize
from diagnose_rce_wasp18b_p8_fallback import verify_historical_inputs
from diagnose_rce_wasp18b_p8_initialization import ROOT, load_saved, pin, read, require


def strict_root(attempt, flux_atol, internal_flux):
    state, audit = attempt["state"], attempt["audit"]
    net = np.asarray(audit.get("broadband_flux", {}).get("net", [np.nan]))
    return bool(state["converged"] and state["status"] == 0
        and state["domain_valid"] and state["physics_valid"]
        and audit["finite_valid_returned_state"]
        and np.max(np.abs(state["scaled_residual"])) <= 1.
        and np.allclose(net, state["radiative_flux"], rtol=1e-9, atol=1e-3)
        and np.max(np.abs(net + state["convective_flux"] - internal_flux)) <= flux_atol)


def selection(row):
    """The actual model tries both direct seeds before any thermal repair."""
    for i, attempt in enumerate(row["attempts"]):
        state = attempt["stages"][-1]["state"]
        if state["converged"] and state["status"] == 0:
            return i
    return next((i for i, attempt in enumerate(row["attempts"])
                 if attempt["state"]["converged"] and attempt["state"]["status"] == 0), None)


def signature(row):
    return dict(parameters=row["parameters"], selected_attempt=row["selected_attempt"],
        policy_passed=row["policy_passed"], overlap=row["overlap"],
        attempts=[{key: a[key] for key in ("seed_case", "state", "strict_root")} for a in row["attempts"]])


def check_transition(repair, stages, options, internal_flux):
    """Keep recomputed thermal inputs distinct from native solver returns."""
    if "source_native_state" not in repair:
        return
    source = next(stage for stage in stages if stage["index"] == repair["source_stage_index"])
    require(repair["source_native_state"] == source["state"], "Thermal native source changed")
    if repair["kind"] != "mask_transition_thermal":
        require(repair["source_state"] == source["state"], "Ordinary thermal input changed")
        return
    before, after = source["state"], repair["source_state"]
    require(not before["converged"] and not after["converged"]
            and np.max(np.abs(before["scaled_residual"])) <= 1., "Invalid transition source")
    net, stability = np.asarray(before["radiative_flux"]), np.asarray(before["stability_residual"])
    tolerance = options["flux_atol"] + options.get("flux_rtol", 0.) * abs(internal_flux)
    mask = np.where(before["convective_mask"], internal_flux - net[1:] >= -tolerance,
                    stability > options["stability_atol"])
    convection = np.r_[0., np.where(mask, internal_flux - net[1:], 0.)]
    expected = dict(convective_mask=mask, convective_flux=convection,
        flux_residual=net + convection - internal_flux,
        scaled_residual=np.r_[(net[0] - internal_flux) / tolerance,
            np.where(mask, stability / options["stability_atol"], (net[1:] - internal_flux) / tolerance)])
    require(mask.tolist() == source["next_convective_mask"], "Transition mask changed")
    for field, value in after.items():
        require(np.allclose(value, expected[field], atol=1e-6, rtol=1e-12)
                if field in expected else value == before[field], "Transition diagnostics changed")


def run(args, report, save):
    _, original = load_saved()
    internal_flux = 5.670374419e-5 * original["configuration"]["column"]["settings"]["internal_temperature"]**4
    baseline, _ = baseline_points()
    bank = root_bank(original)
    coordinates = np.asarray([row["case"]["parameters"] for row in bank])
    lower, upper = (np.asarray(original["configuration"][key]) for key in ("prior_lower", "prior_upper"))
    designs = {mode: make_design(mode, coordinates, lower, upper) for mode in ("prior", "switch")}
    collected, execution, interrupted, repeated = {mode: {} for mode in designs}, [], [], []
    for path in args.inputs:
        saved = read(path)
        require(saved["schema_version"] == SCHEMA and saved["status"] in ("complete", "time_budget"),
                "Unexpected repaired-model evidence")
        verify_historical_inputs(saved["inputs"])
        require(saved["execution_adapter"]["restored"] and saved["diffgrid_compatibility"]["restored"],
                "Unrestored input adapter")
        require(saved["maximum_stages"] == 6 and saved["maximum_evaluations"] == 70
                and saved["maximum_repair_phases"] == 2 and saved["solver_options"] == dict(
                    original["solver_options"], max_residual_fallback=True), "Solver policy changed")
        mode = saved["mode"]
        require(saved["design"] == designs[mode] and saved["prior_lower"] == lower.tolist()
                and saved["prior_upper"] == upper.tolist() and saved["temperature_agreement_K"] == .05,
                "Design or comparison tolerance changed")
        expected = {p["name"] for case in designs[mode] if case["name"] in saved["selected_cases"]
                    for p in case["points"]}
        require(len({row["name"] for row in saved["runs"]}) == len(saved["runs"]), "Duplicate in one batch")
        if saved["status"] == "complete":
            require({row["name"] for row in saved["runs"]} == expected, "Incomplete completed batch")
        execution.append(dict(input=pin(path), status=saved["status"],
                              native_cache_hits=saved["native_cache_hits"],
                              thermal_cache_hits=saved["thermal_cache_hits"]))
        for row in saved["runs"]:
            require(row["name"] in expected and row["parameters"] == baseline[row["name"]]["parameters"],
                    "Probe parameters changed")
            if "policy_passed" not in row:
                interrupted.append(dict(input=pin(path), point=row["name"]))
                continue
            seeds = [bank[i]["case"]["name"] for i in nearest(row["parameters"], coordinates, lower, upper)]
            require(row["ordered_seeds"] == seeds
                    and [a["seed_case"] for a in row["attempts"]] == seeds[:len(row["attempts"])],
                    "Seed order changed")
            require(mode == "prior" or len(row["attempts"]) == 2, "Missing boundary seed")
            for attempt in row["attempts"]:
                previous = attempt["stages"]
                for repair in attempt.get("repairs", []):
                    check_transition(repair, previous, saved["solver_options"], internal_flux)
                    previous = repair["stages"]
                require(attempt["state"] == final_state(attempt), "Reported final state changed")
                require(attempt["strict_root"] == strict_root(
                    attempt, saved["solver_options"]["flux_atol"], internal_flux),
                        "Incorrect strict-root flag")
            chosen = selection(row)
            require(row["selected_attempt"] == chosen and row["policy_passed"] == (
                chosen is not None and row["attempts"][chosen]["strict_root"]), "Incorrect policy selection")
            comparison = classify(row["attempts"])
            require(all(row[k] == v for k, v in comparison.items()
                        if k not in ("selected_attempt", "policy_passed")), "Incorrect overlap comparison")
            if chosen is not None:
                require(row["state"] == row["attempts"][chosen]["state"], "Actual model returned a different state")
            if row["name"] in collected[mode]:
                require(signature(row) == signature(collected[mode][row["name"]]), "Changed completed rerun")
                repeated.append(dict(input=pin(path), point=row["name"]))
            collected[mode][row["name"]] = row

    for mode, design in designs.items():
        require(set(collected[mode]) == {p["name"] for case in design for p in case["points"]},
                f"Incomplete {mode} design")
    rows = [row for group in collected.values() for row in group.values()]
    unchanged = []
    for row in rows:
        old = baseline[row["name"]]
        if old["policy_passed"]:
            require(row["policy_passed"], "Regression at an originally valid point")
            before = old["attempts"][old["selected_attempt"]]["state"]
            after = row["attempts"][row["selected_attempt"]]["state"]
            require(before == after, "Original valid native return changed")
            unchanged.append(row["name"])
    attempts = [a for row in rows for a in row["attempts"]]
    switches = list(collected["switch"].values())
    all_policy_roots_valid = all(row["policy_passed"] for row in rows)
    seed_overlap_passed = all(row["overlap"] == "agree" for row in switches)
    report.update(status="complete", hmc_ready=False, resolved_spectra_evaluated=False,
        prior=summarize(list(collected["prior"].values())), switch=summarize(switches),
        originally_valid_returns_unchanged=unchanged, repaired_policy_points=[row["name"] for row in rows
            if row["policy_passed"] and not baseline[row["name"]]["policy_passed"]],
        attempts=len(attempts), strict_roots=sum(a["strict_root"] for a in attempts),
        failed_attempts=[dict(point=row["name"], seed=a["seed_case"]) for row in rows
                         for a in row["attempts"] if not a["strict_root"]],
        maximum_boundary_temperature_difference_K=max((row["max_temperature_difference_K"]
            for row in switches if "max_temperature_difference_K" in row), default=None),
        disagreements=[dict(point=row["name"], parameters=row["parameters"],
            maximum_temperature_difference_K=row["max_temperature_difference_K"],
            selected_seed=row["attempts"][row["selected_attempt"]]["seed_case"],
            roots=[dict(seed=a["seed_case"], convective_connections=np.flatnonzero(
                a["state"]["convective_mask"]).tolist()) for a in row["attempts"]])
            for row in switches if row["overlap"] == "disagree"],
        execution=execution, interrupted_points=interrupted, repeated_completed_points=repeated,
        all_policy_roots_valid=all_policy_roots_valid, seed_overlap_passed=seed_overlap_passed,
        passed=all_policy_roots_valid and seed_overlap_passed,
        limitations=["Finite primal probes do not certify the whole prior, uniqueness, smoothness, or derivatives.",
                     "No resolved spectra, synthetic recovery, guarded density, or HMC is evaluated here."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    execute(args, "exojax.p8-repaired-seed-summary/1", run,
            [__file__, BASELINE, ROOT / "continuation/check_rce_wasp18b_p8_repaired_seeds.py", *args.inputs])
