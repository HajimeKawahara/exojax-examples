"""Repeat failed P7 grid probes at the same inputs using capped Newton steps.

Keep the trilinear temperature, initial mask, physical tests and all original
failed evaluations. Check the old matrix on each new path without using
those predictions to alter or stop the nonlinear calculation.
"""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import retry_rce_p7_grid_seed_2026_12_15 as grid
from measure_rce_p7_grid_seed_2026_12_15 import ROOT, STUDY, current, job, pin, read, require
from retry_rce_p7_grid_seed_2026_12_15 import audit, measure

ORIGINAL = ROOT/"results/rce_p7_grid_seed_2026_12_15_bound.jsonl"
PROOF = STUDY/"grid_roots.json"


def subset(cases, rows):
    selected = {}
    for case, row in zip(cases, rows, strict=True):
        group, i, p = case
        require((group, i) == (row["group"], row["index"]) and np.array_equal(p, row["parameters"])
                and row["event"] in ("failed", "root"), "Changed grid experiment")
        if row["event"] == "failed":
            key = tuple(p)
            require(key not in selected, "Repeated grid failure")
            selected[key] = case, row
    require(selected, "No failures")
    return selected


def step(x, q, j, mask):
    n = len(x)
    require(n == 33 and j.shape == (65, 36) and np.isfinite(j).all()
            and np.all((1500. <= np.exp(x)) & (np.exp(x) <= 4500.)), "Invalid Newton inputs")
    dx, mask = job.branch.active_step(q, j[:, :n], mask)
    error = float(max(abs(np.exp(x)*dx)))
    flux = float(max(abs(q[:n][np.r_[True, ~mask]])))
    excess = np.max(np.where(mask, abs(q[n:]), q[n:]), initial=0.)
    done = flux <= .001 and excess <= 1.e-9 and error <= 2.e-8
    scale = max(1., float(max(abs(dx))/.04))
    while not np.all((np.log(1500.) <= x+dx/scale) & (x+dx/scale <= np.log(4500.))):
        scale *= 2.
        require(scale < 2.**24, "Correction failed")
    return x+dx/scale, dict(x=x, q=q, jacobian=j, mask=mask, error_K=error,
                           flux=flux, derivative=True, done=bool(done), fraction=1./scale)


def solve(seed, p, forward, native, internal, checkpoint):
    x, mask = current.predict(seed, p)
    path = []
    for i in range(20):
        q, j = forward(x, p, derivative=True)
        y, row = step(x, q, j, mask)
        path.append(row)
        checkpoint(f"newton {i} {row['error_K']:.5g} K {row['flux']:.5g} cgs {row['fraction']:.5g}")
        mask = row["mask"]
        if row["done"]:
            break
        x = y
    else:
        raise ValueError("Correction failed")
    verified = job.solve((x, p, q, j, mask), p, forward, native, internal, checkpoint)
    require(len(verified["path"]) == 1, "Extra correction during certification")
    return dict(verified, path=path, verification=verified["path"][0],
                predictor_q=path[0]["q"], predictor_jacobian=path[0]["jacobian"])


def replay(seed, row):
    p = np.array(row["parameters"])
    x, mask = current.predict(seed, p)
    path = row["path"]
    require(1 <= len(path) <= 20 and path[0]["q"] == row["predictor_q"]
            and path[0]["jacobian"] == row["predictor_jacobian"], "Invalid predictor")
    for i, r in enumerate(path):
        j = np.array(r["jacobian"])
        y, checked = step(x, np.array(r["q"]), j, mask)
        require(job.serializable(checked) == r and r["done"] == (i == len(path)-1),
                "Different Newton step")
        mask = checked["mask"]
        if not r["done"]:
            x = y
    final = row["verification"]
    _, check = step(x, np.array(final["q"]), j, mask)
    require(check["done"] and final["derivative"] is False and
            all(final[k] == job.serializable(check[k]) for k in ("x", "mask", "error_K"))
            and np.array_equal(mask, check["mask"]), "Changed final residual")
    return len(path)


def compare(previous, row):
    attempts = previous["attempts"]
    new = row["path"] if row["event"] == "root" else row["attempts"]
    first = new[0]
    require(first["x"] == attempts[0]["x"] and first["q"] == attempts[0]["q"]
            and first.get("jacobian", first.get("matrix")) == attempts[0]["matrix"], "Changed first matrix")
    old = np.array(attempts[0]["matrix"])[:, :33]
    result = dict(original_stop=previous["error"], original_evaluations=len(attempts),
                  identical_initial_matrix=True, frozen=[])
    if row["event"] == "root":
        mask = np.zeros(32, bool)
        for r in new:
            # Use the actual incoming mask to isolate the effect of changing the matrix.
            try:
                dx, active = job.branch.active_step(np.array(r["q"]), old, mask)
                trial = dict(error_K=float(max(abs(np.exp(r["x"])*dx))),
                             same_mask=active.tolist() == r["mask"])
            except ValueError as exc:
                require(str(exc) in measure.FAILURES, "Unknown affine failure")
                trial = dict(error=str(exc))
            result["frozen"].append(trial)
            mask = np.array(r["mask"])
        result.update(first_fraction=first["fraction"], first_error_K=first["error_K"])
    return result


def experiment(path, mode, partial=True):
    original = pin(ORIGINAL)
    proof = pin(PROOF)
    evidence = grid.review(ORIGINAL, False)
    require(evidence == read(PROOF), "Changed original grid audit")
    initial, base, files, meta, cases = grid.setup(before=mode == "run")
    rows = audit.audit.continuation.read_rows(ORIGINAL)[1:-1]
    failed = subset(cases, rows)
    require(len(failed) == evidence["failures"] and original == pin(ORIGINAL)
            and proof == pin(PROOF), "Incomplete failure controls")
    files.extend([original, proof, pin(__file__), pin(grid.__file__)])
    tests = [x[0] for x in failed.values()]
    if mode == "plan":
        return [(g, i, p.tolist()) for g, i, p in tests]

    def setup():
        return initial, base, files, meta, tests

    with patch.object(measure, "setup", setup), patch.multiple(current, solve=solve, replay=replay):
        if mode == "run":
            measure.measure(path)
            return
        result = audit.analyze(path, partial=partial)
    rows = audit.audit.continuation.read_rows(path)
    for item, row in zip(result["tested"], rows[1:1+len(result["tested"])], strict=True):
        item.update(compare(failed[tuple(row["parameters"])][1], row))
    result.update(schema="exojax.p7-grid-refresh/1", original_failures=evidence["failures"],
                  scope="Failed P7 interpolated starts only. Capped Newton with a fresh physical matrix.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "review"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = experiment(args.path, args.mode, args.output is None)
    if args.mode == "plan":
        print(data)
    if args.mode == "review":
        if args.output:
            with args.output.open("x") as out:
                print(json.dumps(data, indent=2, sort_keys=True, allow_nan=False), file=out)
        print([(t["group"], t["index"], t.get("error", t.get("iterations"))) for t in data["tested"]])
