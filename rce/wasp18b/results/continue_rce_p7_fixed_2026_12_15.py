"""Increase the draw count of completed fixed P7 paths without repeating physical work.

A parent must pass its original review, including all discarded requests.
The earlier short streams can have different lengths. Check replay against
their original terminal events before checking any additional batches.
"""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import check_rce_p7_fixed_2026_12_15 as fixed
import extend_rce_p7_conditional_2026_12_15 as first
from extend_rce_p7_conditional_2026_12_15 import (
    audit, carry, initial, pin, read, require, trajectory_prefix, verify,
)


REPLAY = audit.replay


@contextmanager
def validated(source, plan):
    if "continued_from" in plan:
        with extend(verify(plan["continued_from"]), plan["draws"]) as prior:
            yield first.review(source, prior)
    elif "extension" in plan:
        with first.extend(plan["draws"], verify(plan["extension"]["first"])) as prior:
            yield first.review(source, prior)
    else:
        report = fixed.review(source)
        require(report == read(initial.STUDY/"fixed.json"), "Different fixed pilot")
        yield report


@contextmanager
def extend(source, draws):
    parent = pin(source)
    old = carry.read_rows(source)
    header, last = old[0], old[-1]
    plan = header["settings"]
    require(plan["warmup"] == 0 and draws > plan["draws"] and last["event"] == "complete"
            and old[-2]["event"] == "resolved", "A completed shorter fixed run is required")
    with validated(source, plan) as report:
        meta, settings, files = initial.experiment()
        require(plan == settings and header["report"]["inputs"] == files and report["numerical_replay_passed"]
                and report["candidate_data"] and report["independent_states"] == last["evaluations"],
                "Changed target or incomplete audit")
        verify(parent)
        retained = old[1:-1]
        batches = [r["replay"] for r in retained if r["event"] == "batch"]
        new = dict(plan, draws=draws, continued_from=parent)
        inputs = [*files, parent, pin(__file__), pin(trajectory_prefix.__file__), *carry.lineage(header, old)]
        start = dict(header, settings=new, report=dict(header["report"], inputs=inputs))
        start.pop("continuation", None)
        previous, check = last["runs"], audit.replay

        def replay(history, runs):
            # The parent may itself include an extension with a shorter draw limit.
            (check if runs is previous else REPLAY)(history, runs)

        def experiment():
            return meta, new.copy(), inputs

        combined = trajectory_prefix.replay_both(replay, previous, batches)
        with patch.object(initial, "experiment", experiment), patch.object(audit, "replay", combined), \
                patch.object(audit.trial, "experiment", experiment):
            yield start, retained
        verify(parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "check", "resume", "review"))
    parser.add_argument("parent", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--draws", type=int, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seconds", type=int, default=20500)
    args = parser.parse_args()
    require(0 < args.seconds <= 23000 and args.draws >= 4, "Invalid physical budget or draw count")
    with fixed.active(), extend(args.parent, args.draws) as prior:
        if args.mode == "prepare":
            print(first.prepare(args.source, prior))
        elif args.mode == "review":
            result = first.review(args.source, prior)
            with args.output.open("x") as out:
                print(json.dumps(result, indent=2, allow_nan=False), file=out)
            print(result["calls"], result["independent_states"], result["moving_draws"])
        else:
            first.origin(args.source, prior)
            counts = initial.analyze(args.source, partial=True)
            if args.mode == "check":
                print(counts)
            else:
                require(args.output, "New output required")
                carry.resume("pilot", args.source, args.output, args.seconds)
