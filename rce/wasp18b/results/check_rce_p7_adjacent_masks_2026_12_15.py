"""Change only the initial active set of a cycling linear subproblem.

Retry the failed fresh-matrix probes from the same profiles. A mask is an
initial guess for a linear correction. Each candidate must solve the original
linear problem. The bounded update, physical solver and native checks stand.
"""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import check_rce_p7_grid_refresh_2026_12_15 as fresh
from check_rce_p7_grid_refresh_2026_12_15 import (
    ORIGINAL, PROOF, ROOT, STUDY, audit, current, grid, job, measure, pin, read, require,
)

ATTEMPT = ROOT/"results/rce_p7_grid_refresh_2026_12_15.jsonl"
CHECK = STUDY/"grid_refresh.json"
ORIGINAL_STEP = job.branch.active_step
CYCLES = ("Cycling linearized active set", "Unresolved affine active set")


def alternatives(q, j, mask):
    """Try all single changes and all pairs of contiguous changes in depth order."""
    for width in (1, 2):
        for i in range(len(mask)+1-width):
            guess = mask.copy()
            guess[i:i+width] ^= True
            try:
                dx, active = ORIGINAL_STEP(q, j, guess)
            except ValueError as exc:
                if str(exc) not in CYCLES:
                    raise
                continue
            yield float(max(abs(dx))), i+1, width, dx, active


def choose(q, j, mask, record=None):
    try:
        return ORIGINAL_STEP(q, j, mask)
    except ValueError as exc:
        if str(exc) not in CYCLES:
            raise
        choices = list(alternatives(q, j, mask))
        if not choices:
            raise
        size, start, width, dx, active = min(choices, key=lambda r: r[0])
        if record is not None:
            record.append(dict(error=str(exc), proposals=len(choices), largest_log_change=size,
                               first_interface=start, toggled=width,
                               selected=(1+np.flatnonzero(active)).tolist()))
        return dx, active


def check_steps(row, prior):
    """Verify the old stop and every changed affine initialization separately."""
    result = fresh.compare(prior, row)
    if row["event"] != "root":
        return result
    path = row["path"]
    mask = np.zeros(32, bool)
    changes = []
    for i, t in enumerate(path):
        q, j, x = (np.array(t[k]) for k in ("q", "jacobian", "x"))
        history = []
        dx, mask = choose(q, j[:, :33], mask, history)
        require(t["mask"] == mask.tolist(), "Different active solution")
        if history:
            residual = q+j[:, :33]@dx
            flux = float(max(abs(residual[:33][np.r_[True, ~mask]])))
            stability = float(np.max(abs(residual[33:][mask]), initial=0.))
            require(flux <= .1 and stability <= 1.e-8 and np.all(residual[1:33][mask] <= 0.)
                    and np.all(residual[33:][~mask] <= 0.), "Invalid affine alternative")
            proposal = x+dx
            changes.append(dict(history[0], iteration=i, affine_flux=flux, affine_stability=stability,
                                trial_log_temperature=[float(min(proposal)), float(max(proposal))],
                                fraction=t["fraction"]))
    require(changes and changes[0]["iteration"]+1 == len(prior["attempts"]), "Unrepeated stop")
    for step, old in zip(path[:len(prior["attempts"])], prior["attempts"], strict=True):
        require(old["derivative"] and all(old[k] == step[v] for k, v in
                (("x", "x"), ("q", "q"), ("matrix", "jacobian"))), "Changed original path")
    # The final active set must close with no retry or change of interfaces.
    _, final = fresh.step(x, np.array(row["verification"]["q"]), j, mask)
    require(final["done"] and np.array_equal(final["mask"], mask), "Unverified native check")
    return dict(result, changes=changes)


def experiment(path, mode, partial=True):
    before = [pin(p) for p in (ORIGINAL, PROOF, ATTEMPT, CHECK)]
    previous = fresh.experiment(ATTEMPT, "review", False)
    require(previous == read(CHECK), "Changed Newton history")
    initial, base, files, meta, cases = grid.setup(before=mode == "run")
    rows = audit.audit.continuation.read_rows
    first = fresh.subset(cases, rows(ORIGINAL)[1:-1])
    failed = fresh.subset([a for a, _ in first.values()], rows(ATTEMPT)[1:-1])
    selected = {k: v for k, v in failed.items() if v[1]["error"] in CYCLES}
    require(selected and len(failed) == previous["failures"], "Missing cyclic stops")
    files.extend([*before, pin(fresh.__file__), pin(grid.__file__), pin(job.branch.__file__), pin(__file__)])
    tests = [s for s, _ in selected.values()]
    if mode == "plan":
        return [(g, i, p.tolist()) for g, i, p in tests]

    def setup():
        return initial, base, files, meta, tests

    with patch.object(measure, "setup", setup), patch.object(job.branch, "active_step", choose), \
            patch.multiple(current, solve=fresh.solve, replay=fresh.replay):
        if mode == "run":
            measure.measure(path)
            return
        result = audit.analyze(path, partial=partial)
    records = rows(path)
    for item, row in zip(result["tested"], records[1:1+len(result["tested"])], strict=True):
        item.update(check_steps(row, selected[tuple(row["parameters"])][1]))
    result.update(schema="exojax.p7-adjacent/1", previous_failures=len(failed), cyclic_stops=len(tests),
                  scope="Only the unresolved affine sets after the fresh derivative trial.")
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
