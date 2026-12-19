"""Repeat the discrete P7 study using one initializer across all prior cells."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np

import analyze_rce_p7_bank_2026_12_15 as prior
import check_rce_p7_bounded_2026_12_15 as bounded
import check_rce_p7_conditional_start_2026_12_15 as comparison
from check_rce_p7_bounded_2026_12_15 import ROOT, STUDY, current, fresh, job, masks, pin, read, require, verify


bank = prior.bank
SCOPE = "P7 discrete controls with trilinear log temperatures, radiative starts and bounded Newton corrections."


def root(row, point, seed, internal):
    checked = bounded.root(row, point, seed, internal)
    require(fresh.replay(seed, row) == checked["iterations"], "Different corrections")
    return checked


@contextmanager
def policy():
    (predict, _, files, _, _), _ = bounded.prepare()
    original, anchors, sources = bank.inputs()
    sources.extend([*files, *map(pin, (__file__, bounded.__file__, prior.__file__, comparison.__file__))])
    for anchor in anchors:
        x, p, _ = bank.seed(anchor)
        guess, active = predict(None, p)
        require(np.array_equal(x, guess) and not active.any(), "Different initial temperatures")
    for item in sources:
        verify(item)
    require(job is bank.job and prior.audit.root is bounded.ROOT_CHECK, "Changed trial bindings")
    with patch.object(bank, "inputs", lambda: (original, anchors, sources)), \
            patch.object(current, "predict", predict), patch.object(job, "solve", bounded.solve), \
            patch.object(job.branch, "active_step", masks.choose), patch.object(prior.audit, "root", root):
        yield


def measure(part, path):
    start = monotonic()

    def progress(stage):
        elapsed = monotonic()-start
        print(round(elapsed, 2), stage, flush=True)
        require(elapsed < 25200., "Part budget exhausted")

    with policy(), path.open("x") as stream:
        def record(event, **row):
            if "report" in row:
                row["report"] = dict(row["report"], scope=SCOPE)
            data = dict(event=event, elapsed_s=monotonic()-start, **row)
            print(json.dumps(job.serializable(data), allow_nan=False), file=stream, flush=True)

        try:
            bank.run(part, record, progress)
        except Exception as error:
            record("failed", error=str(error))
            raise


def analyze(paths):
    previous = [ROOT/f"results/rce_p7_bank_2026_12_15_{i}.jsonl" for i in range(len(paths))]
    baseline = prior.analyze(previous)
    with policy():
        result = prior.analyze(paths)
    if result["full_design"]:
        proof = STUDY/"bank.json"
        require(baseline == read(proof), "Changed original prior audit")
        result["archive"][str(proof.relative_to(ROOT))] = pin(proof)["sha256"]
    for key, digest in baseline["archive"].items():
        require(result["archive"].setdefault(key, digest) == digest, "Changed source")
    require(baseline["differences_passed"] and result["differences_passed"], "Unverified prior derivatives")

    pairs = []
    for new, old in zip(paths, previous, strict=True):
        a, b = [list(map(json.loads, path.read_text().splitlines())) for path in (new, old)]
        require(a[0]["report"]["scope"] == a[-1]["report"]["scope"] == SCOPE, "Changed policy")
        states, references = [[r for r in rows if r["event"] == "root"] for rows in (a, b)]
        checks = []
        for state, reference in zip(states, references, strict=True):
            require(state["parameters"] == reference["parameters"], "Different prior points")
            checks.append(bounded.candidate.comparison(state, reference, exact=False))
        first, second = comparison.samples(b), comparison.samples(a)
        require(len(checks) == len(first) == 15 and first.keys() == second.keys(), "Missing comparison")
        measured = comparison.compare(first, second, np.asarray(a[0]["report"]["sigma"]))
        pairs.append(dict(states=checks, spectra=measured))
    passed = all(p["spectra"]["passed"] and all(q["passed"] for q in p["states"]) for p in pairs)
    result.update(schema="exojax.common-prior/1", scope=SCOPE, comparisons=pairs, all_matched=passed)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("plan")
    run = modes.add_parser("run")
    run.add_argument("part", type=int, choices=range(len(bank.GROUPS)))
    run.add_argument("path", type=Path)
    review = modes.add_parser("review")
    review.add_argument("paths", type=Path, nargs="+")
    review.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "run":
        measure(args.part, args.path)
    elif args.mode == "review":
        result = analyze(args.paths)
        if args.output:
            require(result["full_design"], "Incomplete prior study")
            with args.output.open("x") as stream:
                print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), file=stream)
        print(result["all_matched"], [p["spectra"] for p in result["comparisons"]])
    else:
        with policy():
            print([sum(len(g) for g in part) for part in bank.GROUPS])
