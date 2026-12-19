"""Continue the P7 grid pilot with paired final residuals and a fresh physical solve at every new leaf."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import check_rce_p7_paired_residuals_2026_12_16 as paired
import continue_rce_p7_fixed_2026_12_15 as fixed
from continue_rce_p7_fixed_2026_12_15 import carry, first, initial, pin, read, require, verify


bounded = paired.bounded
PILOT = initial.STUDY/"bounded_paths.json"
SCOPE = "Three conditional P7 streams with interpolated initial temperatures and paired residual checks."


def check_pairs(rows):
    count = read(PILOT)["independent_states"]
    roots = [r for r in rows if r["event"] == "root"]
    require(len(roots) >= count and all(("paired" in r) == (i >= count) for i, r in enumerate(roots)),
            "Changed correction policy")
    return [change for i, row in enumerate(roots)
            for change in paired.replay(dict(row, index=i, step=0.))]


def review(source, prior):
    result = first.review(source, prior)
    retries = check_pairs(carry.read_rows(source))
    return dict(result, first_matrix="fresh at each Newton step", paired_retries=retries)


@contextmanager
def validated(source, plan):
    if "continued_from" in plan:
        with extend(verify(plan["continued_from"]), plan["draws"]) as prior:
            yield review(source, prior)
    else:
        # The audit removes the observed depths from its public summary.
        # Give it a copy so the continuation retains the exact original inputs.
        meta, settings, files = initial.experiment()
        with patch.object(initial, "experiment", lambda: (meta, settings.copy(), files)):
            result = bounded.compare(source)
        require(result == read(PILOT) and not check_pairs(carry.read_rows(source)),
                "Different initial trajectories")
        yield result


@contextmanager
def extend(parent, draws):
    with patch.object(fixed, "validated", validated), fixed.extend(parent, draws) as (header, retained):
        header["report"]["scope"] = SCOPE
        header["report"]["inputs"].extend(map(pin, (__file__, paired.__file__, PILOT)))
        with patch.object(initial, "SCOPE", SCOPE), patch.object(bounded.fixed, "SCOPE", SCOPE), \
                patch.object(bounded.job, "solve", paired.solve):
            yield header, retained


def run(args):
    with bounded.experiment(), extend(args.parent, args.draws) as prior:
        if args.mode == "prepare":
            return dict(first.prepare(args.source, prior), first_matrix="fresh at each Newton step")
        if args.mode == "review":
            data = review(args.source, prior)
            with args.output.open("x") as stream:
                print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False), file=stream)
            return {k: data[k] for k in ("calls", "moving_draws", "paired_retries", "depth_limited_draws")}
        rows = first.origin(args.source, prior)
        status = initial.analyze(args.source, partial=True)
        check_pairs(rows)
        if args.mode == "check":
            return dict(status, first_matrix="fresh at each Newton step")
        require(status.get("status") == "incomplete", "Complete trajectory")
        return carry.resume("pilot", args.source, args.output, args.seconds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "check", "resume", "review"))
    parser.add_argument("parent", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--draws", type=int, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seconds", type=int, default=20500)
    args = parser.parse_args()
    require(0 < args.seconds <= 23000 and (args.output or args.mode in ("check", "prepare")),
            "Supply a valid budget and a fresh output")
    print(run(args))
