"""Measure source, equilibrium and pressure effects at one P7 candidate."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import analyze_rce_p8_matched_2026_12_15 as checks
import measure_rce_p8_pressure_2026_12_15 as trial
from measure_rce_p8_pressure_2026_12_15 import ROOT, pin, read, require, verify


def tag(n):
    return f"pressure_2026_12_15_{n}"


def evaluate(n, prepare=False):
    """Use the original checks with a separate reference for each layer count."""
    a = trial.anchor(n)
    prefix = "results/rce_p8_"+tag(n)

    def controls(item, path):
        test = trial.matched.controls(item, path)
        test["inputs"] = trial.checked.setup.unique_inputs([*test["inputs"], pin(__file__)])
        return test

    driver = SimpleNamespace(anchor=lambda: a, grid=trial.grid, checked=trial.checked,
        request=trial.request, controls=controls, configured=trial.configured,
        audit=trial.matched.audit, __file__=trial.__file__)
    with patch.multiple(checks, TAG=tag(n), PREFIX=prefix, trial=driver):
        if prepare:
            return checks.prepare()
        check = checks.review()
    archive = check.pop("archive")
    root = read(ROOT/(prefix+"_p7_root.json"))
    record = read(ROOT/(prefix+"_p7.json"))
    require(root["pressure_nodes_bar"] == a.saved["pressure_nodes_bar"] and root["layers"] == n
            and root["source_profile"] == a.descriptor["source"] and record["layers"] == n
            and archive[str(Path(__file__).resolve().relative_to(ROOT))] == pin(__file__)["sha256"],
            "Changed candidate grid")
    with np.load(verify(record["measurements"])) as data:
        t, dt = data["temperature_K"][0], data["temperature_response"]
        f, j = data["prediction"][0], data["spectral_jacobian"]
    default = SimpleNamespace(**dict(vars(a), prediction=a.default, j7=a.default_jac))
    cell = checks.compare(default, a.t, a.dt7, a.prediction, a.j7)
    total = checks.compare(default, t, dt, f, j)
    require(abs(total["conditional_log_ratio"]-check["conditional_log_ratio"]
                -cell["conditional_log_ratio"]) < 1.e-9, "Different reference for likelihood increments")
    check.update(layers=n, scope="Change of broadband radiation at the same faces and resolved cell source.",
                 fixed_temperature_flux_residual_cgs=root["fixed_temperature"][:n+1])
    result = dict(layers=n, after_source_change=cell, after_equilibration=check, both_changes=total)
    return a, (t, dt, f, j), result, archive


def compare(a, state, b, new):
    t, dt, f, j = state
    tt, dtt, ff, jj = new
    require(np.array_equal(a.p, b.p) and np.array_equal(a.sigma, b.sigma)
            and np.array_equal(a.observed, b.observed) and a.layers < b.layers
            and a.saved["model_fingerprint"] == b.saved["model_fingerprint"], "Conflicting grids")
    # Compare native center values to a log-pressure interpolation, including the bottom.
    target, source = [np.log(c.saved["pressure_nodes_bar"]) for c in (a, b)]
    require(np.all(np.diff(target) > 0.) and np.all(np.diff(source) > 0.)
            and np.array_equal(target[[0, -1]], source[[0, -1]]), "Changed pressure interval")
    temp = np.interp(target, source, tt)
    response = np.column_stack([np.interp(target, source, d) for d in dtt.T])
    first = SimpleNamespace(t=t, dt7=dt, prediction=f, j7=j, sigma=a.sigma, observed=a.observed)
    effect = checks.compare(first, temp, response, ff, jj)
    # Both predictions in this pair use P8 radiation.
    effect["first_chi_square"] = effect.pop("p7_chi_square")
    effect["first_score"] = effect.pop("p7_score")
    return dict(first=a.layers, second=b.layers, **effect)


def review(layers):
    archive, cases, comparisons, previous = {}, [], [], []
    require(layers == list(trial.LAYERS[:len(layers)]), "Expected a prefix of the three grids")
    for n in layers:
        a, state, result, files = evaluate(n)
        for key, digest in files.items():
            require(archive.setdefault(key, digest) == digest, "Conflicting input")
        for old, earlier in previous:
            comparisons.append(compare(old, earlier, a, state))
        previous.append((a, state))
        cases.append(result)
    return dict(schema="exojax.p8-candidate-pressure/1", archive=archive,
        scope="One candidate input. The same endpoints, fixed line tables and 121 bins on each grid.",
        parameters=a.p.tolist(), model=a.saved["model_fingerprint"]["sha256"],
        cases=cases, pressure_comparisons=comparisons, completed_grids=layers,
        all_responses_verified=all(c["after_equilibration"]["derivative_verified"] for c in cases),
        prior_verified=False, hmc_ready=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", type=int, choices=trial.LAYERS)
    modes.add_argument("--layers", type=int, nargs="+", choices=trial.LAYERS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.prepare:
        require(not args.output, "Preparation already specifies the output")
        print(evaluate(args.prepare, prepare=True))
    else:
        report = review(args.layers)
        if args.output:
            with args.output.open("x") as out:
                print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False), file=out)
        print(report["completed_grids"], report["all_responses_verified"])
        for r in report["pressure_comparisons"]:
            print(r["first"], r["second"], r["norm_sigma"], r["relative_J"])
