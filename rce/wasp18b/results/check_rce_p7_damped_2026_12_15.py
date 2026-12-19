"""Shorten an initial guess that crossed the P7 prior. Re-evaluate every point."""

import argparse
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np

import analyze_rce_p7_candidate_2026_12_15 as audit
from measure_rce_p7_candidate_2026_12_15 import ROOT, job, pin, read, require, verify

run = audit.run
INITIAL = ROOT / "results/rce_p7_candidate_2026_12_15.jsonl"
BOUNDARY = ROOT / "mceg/studies/wasp18b/boundary.json"
UNCHANGED = run.location


def step(meta, data, previous):
    t, f, j = map(np.asarray, previous)
    y, s = map(np.asarray, (data["observed"], data["uncertainty"]))
    q, r = np.linalg.qr(j/s[:, None], mode="reduced")
    d = np.linalg.solve(r, q.T@((y-f)/s))
    lo, hi = map(np.asarray, (meta["prior_lower"], meta["prior_upper"]))
    require(np.all((lo < t) & (t < hi)) and np.isfinite(d).all(), "Invalid current point")
    limits = np.divide(np.where(d > 0., hi, lo)-t, d, where=d != 0., out=np.full(t.shape, np.inf))
    fraction = .5*limits.min() if limits.min() <= 1. else 1.
    candidate = t+fraction*d
    require(0. < fraction <= 1. and np.all((lo < candidate) & (candidate < hi)), "Noninterior start")
    return dict(previous=t.tolist(), unconstrained=(t+d).tolist(), fraction=float(fraction),
                candidate=candidate.tolist())


def location(meta, data, previous):
    return np.asarray(step(meta, data, previous)["candidate"])


def rows(path):
    return list(map(json.loads, path.read_text().splitlines()))


def boundary():
    meta, data, anchors, files, previous = run.inputs()
    source = rows(INITIAL)
    require([r["event"] for r in source] == ["model", "batch", "anchor", "root", "resolved",
            "batch", "root", "resolved", "failed"] and source[-1]["error"] == "Start outside the box"
            and source[0]["report"]["inputs"] == files, "Wrong interrupted search")
    a = source[2]
    x, p, m = run.bank.seed(anchors[0])
    seed = x, p, np.asarray(a["q"]), np.asarray(a["matrix"]), m
    s, y = map(np.asarray, (data["uncertainty"], data["observed"]))
    seen = {}
    chi = [float(np.sum(((y-previous[1])/s)**2))]
    for batch, index in ((1, 3), (5, 6)):
        point = UNCHANGED(meta, data, previous)
        require(np.array_equal(point, location(meta, data, previous))
                and source[index+1]["points"] == source[batch]["points"] == [point.tolist()],
                "Changed previous proposal")
        audit.controls.audit.root(source[index], point, seed, meta["internal_flux"])
        measured = source[index+1]
        run.pilot.accept(measured["points"], measured["prediction"], measured["response"],
                         measured["diagnostics"], seen)
        previous = (point, *seen[tuple(point)])
        chi.append(float(np.sum(((y-previous[1])/s)**2)))
    result = step(meta, data, previous)
    require(result["unconstrained"][1] < meta["prior_lower"][1] and result["fraction"] < .5
            and result["candidate"][1] > meta["prior_lower"][1], "Changed rejected proposal")
    try:
        UNCHANGED(meta, data, previous)
    except ValueError as exc:
        require(str(exc) == source[-1]["error"], "Unexpected rejection")
    else:
        raise ValueError("The original rejection did not repeat")
    archive = {str(verify(i).relative_to(ROOT)): i["sha256"] for i in [*files, meta["manifest"],
               *map(pin, [__file__, INITIAL, INITIAL.with_suffix(".log"), audit.__file__, audit.controls.audit.__file__])]}
    return dict(schema="exojax.p7-guess/1", archive=archive, chi_square=chi, lower=meta["prior_lower"],
                upper=meta["prior_upper"], proposal=result, evaluated_outside=False,
                scope="Initialization only. The prior, observations and objective stay fixed.")


def rule():
    require(read(BOUNDARY) == boundary(), "Different initialization test")
    return dict(driver=pin(__file__), prior_check=pin(BOUNDARY),
                rule="Keep feasible steps. Otherwise take half the distance to the first boundary.")


def measure(path):
    initial = monotonic()
    policy = rule()
    with path.open("x") as stream:
        def checkpoint(stage):
            seconds = monotonic()-initial
            print(round(seconds, 2), stage, flush=True)
            require(seconds < 25200., "Initialization budget exhausted")

        def record(event, **fields):
            if event in ("model", "complete"):
                fields["initialization"] = policy
            row = dict(event=event, elapsed_s=monotonic()-initial, **fields)
            print(json.dumps(job.serializable(row), allow_nan=False), file=stream, flush=True)

        try:
            with patch.object(run, "location", location):
                run.run(record, checkpoint)
        except Exception as exc:
            record("failed", error=str(exc))
            raise


def review(path, partial):
    policy = rule()
    with patch.object(run, "location", location):
        result = audit.analyze(path, partial)
    if result.get("status") == "pending":
        return result
    before, after = rows(INITIAL), rows(path)
    require(after[0]["initialization"] == after[-1]["initialization"] == policy, "Changed update rule")
    repeats = []
    for i in (4, 7):
        require(before[i]["points"] == after[i]["points"], "Changed initial path")
        repeats.append(all(before[i][k] == after[i][k] for k in ("prediction", "response", "diagnostics"))
                       and all(before[i-1][k] == after[i-1][k] for k in ("temperature", "temperature_response")))
    require(all(repeats) and result["candidate"] == read(BOUNDARY)["proposal"]["candidate"],
            "Changed location or repeated temperature and spectrum controls")
    for p in (__file__, BOUNDARY):
        result["archive"][str(Path(p).relative_to(ROOT))] = pin(p)["sha256"]
    return dict(result, initialization=policy, repeated_controls=repeats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run", "review"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        measure(args.path)
    else:
        require(args.action != "check" or args.path.resolve() == INITIAL, "Unexpected initial report")
        data = boundary() if args.action == "check" else review(args.path, not args.output)
        if args.output:
            with args.output.open("x") as stream:
                print(json.dumps(data, allow_nan=False, sort_keys=True, indent=2), file=stream)
        print({k: v for k, v in data.items() if k not in ("archive", "states", "linear_energy")})
