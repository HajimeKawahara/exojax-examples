"""Start each conditional correction with the current physical derivative.

Keep the same cold predictor and stopping tests. Recompute the matrix at the
predictor before making a correction. Retain every subsequent matrix refresh
so that a CPU review can reproduce every temperature and active set.
"""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import analyze_rce_p7_selection_2026_12_15 as selection
from preflight_rce_wasp18b_p8_opacity_completion import pin, require

initial = selection.conditional
job = initial.audit.trial.job
BASE, CHECK, SOLVE = initial.experiment, initial.analyze, job.solve


def predict(seed, p):
    x, u, q, j, mask = seed
    n = len(x)
    dx, active = job.branch.active_step(q+j[:, n:]@(p-u), j[:, :n], mask)
    return (x if np.array_equal(u, p) else x+dx), active


def solve(seed, p, forward, certify, internal, checkpoint):
    x, mask = predict(seed, p)
    q, jac = forward(x, p, derivative=True)
    checkpoint("current_matrix")
    updates = []

    def record(y, v, *, derivative):
        values, matrix = forward(y, v, derivative=derivative)
        if derivative:
            updates.append(matrix)
        return values, matrix

    result = SOLVE((x, p, q, jac, mask), p, record, certify, internal, checkpoint)
    require(updates and np.array_equal(updates.pop(), result["jacobian"]), "Missing final physical matrix")
    return dict(result, predictor_q=q, predictor_jacobian=jac, refreshed=updates)


def replay(seed, row):
    p = np.asarray(row["parameters"])
    x, mask = predict(seed, p)
    n = len(x)
    q, j = np.asarray(row["predictor_q"]), np.asarray(row["predictor_jacobian"])
    matrix = j[:, :n]
    require(j.shape == (2*n-1, n+3) and np.isfinite(j).all()
            and np.max(abs(q-row["path"][0]["q"])) < .001, "Invalid current derivative")
    _, mask = job.branch.active_step(q, matrix, mask)
    updates = iter(row["refreshed"])
    require(0 < len(row["path"]) <= 20, "Correction budget")
    for i, trial in enumerate(row["path"]):
        q = np.asarray(trial["q"])
        require(np.array_equal(x, trial["x"]) and trial["derivative"] == bool(i and i%6 == 0)
                and np.isfinite(q).all() and np.all((1500. <= np.exp(x)) & (np.exp(x) <= 4500.)),
                "Changed temperature or refresh")
        if trial["derivative"]:
            matrix = np.asarray(next(updates))[:, :n]
        dx, mask = job.branch.active_step(q, matrix, mask)
        error = float(max(abs(np.exp(x)*dx)))
        flux = max(abs(q[:n][np.r_[True, ~mask]]))
        excess = np.max(np.where(mask, abs(q[n:]), q[n:]), initial=0.)
        done = flux <= .001 and excess <= 1.e-9 and error <= 2.e-8
        require(error == trial["error_K"] and np.array_equal(mask, trial["mask"])
                and done == (i+1 == len(row["path"])), "Changed nonlinear correction")
        x = x+dx
    require(next(updates, None) is None, "Unused correction")
    return len(row["path"])


def experiment():
    meta, settings, files = BASE()
    return meta, settings, [*files, pin(__file__)]


def analyze(source, partial):
    output = CHECK(source, partial)
    rows = initial.audit.continuation.read_rows(source)
    model = rows[0]
    seed = tuple(map(np.array, (model["x"], model["report"]["parameters"], model["q"],
                                model["matrix"], model["mask"])))
    require(pin(__file__) in model["report"]["inputs"], "Wrong solver")
    counts = [replay(seed, row) for row in rows if row["event"] == "root"]
    if not partial:
        require(len(counts) == output["independent_states"], "Incomplete trajectory")
    return dict(output, nonlinear_corrections=counts, first_matrix="current predictor")


@contextmanager
def active():
    with patch.object(job, "solve", solve), patch.multiple(initial, experiment=experiment, analyze=analyze):
        yield


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "review"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with active():
        if args.mode == "plan":
            print(experiment()[1]["starts"])
        elif args.mode == "run":
            initial.run(args.path)
        elif args.output:
            result = selection.analyze("conditional", args.path)
            with args.output.open("x") as stream:
                print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), file=stream)
            print(result["calls"], result["independent_states"], result["nonlinear_corrections"])
        else:
            report = analyze(args.path, partial=True)
            print({k: v for k, v in report.items() if k in ("status", "spectra", "nonlinear_corrections")})
