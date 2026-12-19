"""Displace the largest temperature drop in the measured P7 pilot profiles."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import check_rce_p7_paired_residuals_2026_12_16 as paired
from check_rce_p7_bounded_2026_12_15 import ROOT, STUDY, audit, current, fresh, job, masks, measure, pin, read, require

bounded = paired.bounded
SIDES = ("hot", "cool")


def references(files):
    cold = bounded.reference(ROOT/"results/rce_p7_bank_2026_12_15_1.jsonl", STUDY/"bank.json", files)
    warm = bounded.reference(ROOT/"results/rce_p7_fixed_six_2026_12_15_1.jsonl", STUDY/"fixed_6.json", files)
    control, = [r for r in cold if r["event"] == "root" and r["index"] == 4 and r["step"] == 0.]
    roots = [r for r in warm if r["event"] == "root"]
    points = np.asarray([r["parameters"] for r in roots])
    proof = read(STUDY/"fixed_6.json")
    require(proof["numerical_replay_passed"] and proof["prefix_identical"] and
            np.array_equal(points, [r["parameters"] for r in proof["states"]])
            and np.max(abs(points[:3]-warm[0]["settings"]["starts"])) < 1.e-14, "Changed fixed trial")
    indices = sorted({0, 1, 2, *map(int, points.argmin(0)), *map(int, points.argmax(0))})
    return [(-1, control), *((i, roots[i]) for i in indices)]


def displace(t, side):
    """Copy only one endpoint of the steepest decrease in log temperature."""
    x = np.log(t)
    k = int(np.argmax(x[:-1]-x[1:]))
    require(side in SIDES and 0 < k < len(t)-2 and x[k] > x[k+1], "Invalid front")
    target = k+1 if side == "hot" else k
    x[target] = x[2*k+1-target]
    return x, k


@contextmanager
def experiment(side, before=False):
    (_, base, files, meta, _), _ = bounded.prepare(before)
    files.extend(map(pin, (__file__, paired.__file__, bounded.__file__)))
    rows = references(files)
    positions, cases = {}, []
    for i, r in rows:
        p = np.array(r["parameters"])
        require(tuple(p) not in positions and not any(r["native"]["convective_mask"]), "Ambiguous input")
        positions[tuple(p)] = displace(r["temperature"], side)[0]
        cases.append((side, i, p))

    def predict(seed, p):
        return positions[tuple(p)].copy(), np.zeros(32, bool)

    with patch.object(measure, "setup", lambda: (predict, base, files, meta, cases)), \
            patch.object(job.branch, "active_step", masks.choose), \
            patch.multiple(current, solve=paired.solve, replay=fresh.replay):
        yield rows


def check(path, side):
    with experiment(side) as rows:
        data = audit.analyze(path)
        for (i, original), state, r in zip(rows, data["tested"], bounded.READ(path)[1:-1], strict=True):
            x, k = displace(original["temperature"], side)
            require(i == state["index"] and state["group"] == side, "Changed order")
            state.update(edge=k, initial_shift_K=float(max(abs(np.exp(x)-original["temperature"]))))
            if not state["failed"]:
                state.update(comparison=bounded.candidate.comparison(r, original, exact=False),
                             changes=bounded.verified_changes(r), retries=paired.replay(dict(r, step=0.)),
                             final_pair_K=r["temperature"][k:k+2])
    return data


def review(paths):
    archive, tests = {}, {}
    for side, path in zip(SIDES, paths, strict=True):
        result = check(path, side)
        for key, value in result["archive"].items():
            require(archive.setdefault(key, value) == value, "Conflicting measurements")
        tests[side] = result["tested"]
    return dict(schema="exojax.p7-displaced-starts/1", archive=archive, tests=tests, branch_prior_assigned=False,
                scope="P7 prior anchor 4 as a control, three starts and the axis extrema among the 105 fixed requests.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "check", "review"))
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--side", choices=SIDES)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "plan":
        for side in SIDES:
            with experiment(side, True) as rows:
                print(side, [(i, displace(r["temperature"], side)[1]) for i, r in rows])
    elif args.mode == "review":
        data = review(args.paths)
        with args.output.open("x") as out:
            print(json.dumps(data, indent=2, sort_keys=True, allow_nan=False), file=out)
    else:
        path, = args.paths
        require(args.side in SIDES, "Missing initial profile")
        if args.mode == "run":
            with experiment(args.side, True):
                measure.measure(path)
        else:
            data = check(path, args.side)
            print(data["roots"], data["failures"])
