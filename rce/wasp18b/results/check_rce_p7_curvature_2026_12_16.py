"""Differentiate measured P7 scores in the metric of the fixed pilot."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import check_rce_p7_scores_2026_12_15 as score
from check_rce_p7_scores_2026_12_15 import ROOT, audit, current, initial, pin, require, trial
from replay_rce_p8_requests_2026_12_15 import STUDY, digest, name, reviewed


SCREEN = STUDY/"step_control.json"
REPLAY = STUDY/"requests_fixed_6.json"
PARENT = STUDY/"fixed_6.json"
SCOPE = "Two logit widths on each axis at the largest local affine curvature of the six-draw fixed P7 trial."


def responses(rows):
    bank = {}
    for r in rows:
        if r["event"] == "resolved":
            trial.accept(r["points"], r["prediction"], r["response"], r["diagnostics"], bank)
    return bank


def setup():
    screen, proof = reviewed(SCREEN), reviewed(PARENT)
    record = reviewed(REPLAY)
    raw, = [ROOT/k for k in record["archive"] if k.endswith(".jsonl")]
    require(screen["archive"][name(PARENT)] == record["archive"][name(PARENT)] == digest(PARENT)
            and proof["archive"][name(raw)] == record["archive"][name(raw)] == digest(raw)
            and proof["numerical_replay_passed"], "Changed parent")
    rows = audit.continuation.read_rows(raw)
    reference = rows[0]["settings"]
    meta, plan, files = current.experiment()
    shared = {k: plan[k] for k in ("observed", "sigma", "lower", "upper")}
    require(rows[-1]["event"] == "complete" and all(reference[k] == value for k, value in shared.items())
            and all(reference[k] == value for k, value in proof["settings"].items()), "Wrong physical reference")
    bank = responses(rows)
    require([list(p) for p in bank] == [r["point"] for r in screen["curvature"]]
            == [r["parameters"] for r in proof["states"]], "Unmatched measurements")
    worst = max(screen["curvature"], key=lambda r: r["affine"])
    p = worst["point"]
    center, = [r for r in rows if r["event"] == "root" and r["parameters"] == p]
    files.extend(map(pin, (SCREEN, PARENT, REPLAY, raw, __file__, score.__file__, audit.recovery.__file__)))
    return (meta, dict(shared, point=p, name="fixed_6", error=worst["affine"]), files), (center, *bank[tuple(p)])


def curvature(settings, bank, plan):
    """Differentiate the negative log density including the logit Jacobian."""
    lo, hi, y, s = map(np.array, (settings[k] for k in ("lower", "upper", "observed", "sigma")))
    factor = np.linalg.cholesky(plan["inverse_mass"])
    step = plan["step_size"]

    def gradient(p):
        f, j = bank[tuple(p)]
        u = (p-lo)/(hi-lo)
        return (hi-lo)*u*(1.-u)*(j.T@((f-y)/s**2))+2.*u-1.

    pairs = list(score.stencil(settings))
    require(len(bank) == len(pairs) == 12 and all(tuple(p) in bank for _, _, p in pairs), "Missing score")
    estimates = []
    for offset in (0, 2):
        columns = []
        for i in range(3):
            a, h, m = pairs[4*i+offset]
            b, k, p = pairs[4*i+offset+1]
            require(a == b == i and h == k, "Different stencil")
            columns.append((gradient(p)-gradient(m))/(2*h))
        matrix = factor.T@np.column_stack(columns)@factor
        symmetric = .5*(matrix+matrix.T)
        scale = max(1., np.linalg.norm(symmetric, 2))
        skew = float(np.linalg.norm(matrix-matrix.T, 2)/scale)
        eig = np.linalg.eigvalsh(symmetric)*step**2
        estimates.append(dict(logit_steps=[pairs[4*i+offset][1] for i in range(3)],
                              matrix=matrix.tolist(), symmetry_error=skew,
                              scaled_eigenvalues=eig.tolist(), half_step_maximum=float(eig[-1]/4)))
    first, second = [np.array(r["matrix"]) for r in estimates]
    error = float(np.linalg.norm(first-second, 2)/max(1., np.linalg.norm(second, 2)))
    return dict(point=settings["point"], estimates=estimates, relative_error=error,
                above_four_at_both_widths=all(r["scaled_eigenvalues"][-1] > 4. for r in estimates),
                below_four_after_halving=all(r["half_step_maximum"] < 4. for r in estimates),
                passed=bool(max(error, *(r["symmetry_error"] for r in estimates)) <= 1.e-4))


def previous():
    plan = reviewed(PARENT)["settings"]
    archive = {name(f): digest(f) for f in (PARENT, SCREEN, __file__, score.__file__, trial.__file__)}
    tests = {}
    for case in ("fixed", "conditional"):
        report = STUDY/("scores_"+case+".json")
        raw = ROOT/("results/rce_p7_scores_2026_12_15_"+case+".jsonl")
        proof = reviewed(report)
        require(digest(raw) == proof["archive"][name(raw)] and proof["passed"] and
                score.review(raw, *score.inputs(case, ROOT/("results/rce_p7_"+case+"_2026_12_15.jsonl")),
                             False) == proof, "Unverified pilot stencil")
        rows = audit.continuation.read_rows(raw)
        tests[case] = curvature(rows[0]["settings"], responses(rows), plan)
        archive.update({name(f): digest(f) for f in (report, raw)})
    return dict(schema="exojax.p7-curvature/1", archive=archive, tests=tests, full_matrix_tolerance=1.e-4,
                step_size=plan["step_size"], inverse_mass=plan["inverse_mass"],
                scope="Physical score differences in the fixed P7 metric at step 0.48. No new NUTS draws.")


def analyze(path):
    result = previous()
    settings, center = setup()
    with patch.object(score, "SCOPE", SCOPE):
        control = score.review(path, settings, center, False)
    for k, v in control.pop("archive").items():
        require(result["archive"].setdefault(k, v) == v, "Conflicting evidence")
    rows = audit.continuation.read_rows(path)
    control["affine_maximum"] = control.pop("weighted_norm")
    control["schema"] = "exojax.p7-peak-scores/1"
    result["control"] = control
    result["tests"]["maximum"] = curvature(settings[1], responses(rows), reviewed(PARENT)["settings"])
    result["all_first_derivatives_passed"] = control["passed"]
    result["all_second_derivatives_passed"] = all(v["passed"] for v in result["tests"].values())
    result["passed"] = result["all_first_derivatives_passed"] and result["all_second_derivatives_passed"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "review"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "run":
        design, _ = setup()
        with current.active(), patch.multiple(initial, SCOPE=SCOPE, experiment=lambda: design), \
                patch.object(trial, "batch", score.batch):
            initial.run(args.path)
    else:
        if args.mode == "plan":
            print(setup()[0][1]["point"])
            result = previous()
        else:
            result = analyze(args.path)
        if args.output:
            with args.output.open("x") as stream:
                print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True), file=stream)
        for key, row in result["tests"].items():
            print(key, row["passed"], row["relative_error"], row["estimates"][-1]["scaled_eigenvalues"])
