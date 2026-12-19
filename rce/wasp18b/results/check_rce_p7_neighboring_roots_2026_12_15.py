"""Move one P7 temperature front in both directions and re-solve at fixed inputs."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import analyze_rce_p7_thermal_mode_2026_12_15 as mode
import check_rce_p7_bounded_2026_12_15 as bounded
from check_rce_p7_bounded_2026_12_15 import STUDY, audit, current, fresh, job, masks, measure, pin, read, require


SIDES = ("upper", "lower", "center")
DISTANCES = (0., .001, .05)
PROOF = STUDY/"growing_mode.json"


@contextmanager
def experiment(side):
    report = mode.review()
    require(report == read(PROOF) and report["growth_confirmed"], "Unverified P7 mode")
    (guess, base, files, meta, _), _ = bounded.prepare()
    files.extend(map(pin, (__file__, PROOF, mode.__file__, mode.trial.__file__, mode.SOURCE)))
    info, _, _, direction, _, _, _ = mode.trial.inputs()
    k = info["peak_layer"]
    require(k == 9 and side in SIDES, "Unknown displacement")

    def initial(seed, point):
        x, active = guess(seed, point)
        if side != "center":
            # Stop at equality with the adjacent level in the initial profile only.
            n = k-1 if side == "upper" else k+1
            step = (x[n]-x[k])/(direction[k]-direction[n])
            require(step > 0. if n < k else step < 0., "Reversed temperature direction")
            x = x+step*direction
            require(abs(x[k]-x[n]) < 1.e-12, "Wrong front position")
        require(not active.any() and np.all((1500. <= np.exp(x)) & (np.exp(x) <= 4500.)), "Invalid start")
        return x, active

    cases = [(side, i, info["parameters"]+h*np.array([.4, .3, .2])) for i, h in enumerate(DISTANCES)]
    for _, _, point in cases:
        initial(base, point)
    with patch.object(measure, "setup", lambda: (initial, base, files, meta, cases)), \
            patch.object(job.branch, "active_step", masks.choose), \
            patch.multiple(current, solve=fresh.solve, replay=fresh.replay):
        yield [np.exp(initial(base, p)[0][k]) for _, _, p in cases]


def review(side, path):
    with experiment(side):
        data = audit.analyze(path)
    profiles = bounded.READ(path)[1:-1]
    for state, r in zip(data["tested"], profiles, strict=True):
        if not state["failed"]:
            state.update(changes=bounded.verified_changes(r), peak_K=r["temperature"][9])
    data.update(schema="exojax.p7-front-shift/1", side=side, distances=list(DISTANCES),
                scope="P7 anchor 4 and two inward offsets. Use the same bounded solver at every initial profile.")
    return data, profiles


def compare(paths):
    groups = [review(side, path) for side, path in zip(SIDES, paths, strict=True)]
    archive = {}
    for summary, _ in groups:
        for key, digest in summary["archive"].items():
            require(archive.setdefault(key, digest) == digest, "Different source")
    points = []
    for i, rows in enumerate(zip(*(p for _, p in groups), strict=True)):
        point = rows[0]["parameters"]
        require(all(r["parameters"] == point and r["index"] == i for r in rows), "Different positions")
        states = [d["tested"][i] for d, _ in groups]
        pairs = []
        for a, b in ((0, 1), (0, 2), (1, 2)):
            if states[a]["failed"] or states[b]["failed"]:
                continue
            pair = bounded.candidate.comparison(rows[a], rows[b], exact=False)
            pairs.append(dict(first=SIDES[a], second=SIDES[b], **pair))
        points.append(dict(parameters=point, checks=states, comparisons=pairs))
    return dict(schema="exojax.p7-neighboring-roots/1", archive=archive, points=points,
                evaluations=len(SIDES)*len(DISTANCES), failures=sum(d["failures"] for d, _ in groups),
                branch_prior_assigned=False, continuous_support_verified=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "check", "review"))
    parser.add_argument("paths", type=Path, nargs="*")
    parser.add_argument("--side", choices=SIDES)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "review":
        result = compare(args.paths)
        if args.output:
            with args.output.open("x") as stream:
                print(json.dumps(result, indent=2, allow_nan=False, sort_keys=True), file=stream)
        print(result["evaluations"], result["failures"])
    elif args.mode == "check":
        result, _ = review(args.side, args.paths[0])
        print([(s.get("peak_K"), s.get("error"), s.get("energy", {}).get("unstable")) for s in result["tested"]])
    else:
        with experiment(args.side) as starts:
            print(args.side, starts, flush=True)
            if args.mode == "run":
                measure.measure(args.paths[0])
