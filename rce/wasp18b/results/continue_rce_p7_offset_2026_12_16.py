"""Check later P7 draws in logit coordinates while preserving the historical pilot audits."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import continue_rce_p7_fixed_2026_12_15 as parent
import replay_rce_p7_logits_2026_12_16 as coordinates
from continue_rce_p7_fixed_2026_12_15 import carry, first, fixed, initial, pin, require
from replay_rce_p8_requests_2026_12_15 import name


@contextmanager
def translated():
    """Audit dynamics and selection independently using the recorded logits."""
    controls = {}

    def checked(plan, index, run, bank, part):
        direct = (coordinates.DYNAMICS, coordinates.SELECT)[part]
        # Completed legacy parents retain their original verification and hashes.
        if plan["draws"] <= 6:
            return direct(plan, index, run, bank)
        trees, choices, diagnostic = coordinates.inspect(plan, index, run, bank)
        if diagnostic["rounded_to_lower"]:
            # Reproduce the failed audit without changing the physical dynamics.
            with np.errstate(divide="ignore", invalid="ignore"):
                try:
                    coordinates.SELECT(plan, index, run, bank)
                except ValueError as error:
                    require(str(error) == "Nonfinite proposal weight", "Unexpected inverse failure")
                    diagnostic["previous_error"] = str(error)
                else:
                    raise ValueError("Unconfirmed round-trip failure")
        key = (plan["draws"], index)
        require(controls.setdefault(key, diagnostic) == diagnostic, "Inconsistent coordinate replay")
        return (trees, choices)[part]

    def dynamic(*args):
        return checked(*args, 0)

    def select(*args, likelihood=None):
        require(likelihood is None, "Expected independent P7 errors")
        return checked(*args, 1)

    with patch.object(coordinates.trajectory_audit, "check", dynamic), patch.object(coordinates.selection, "check", select):
        yield controls


def run(args):
    with fixed.active(), translated() as controls, parent.extend(args.parent, args.draws) as prior:
        if args.mode == "prepare":
            return first.prepare(args.source, prior)
        if args.mode == "review":
            result = first.review(args.source, prior)
            result["logits"] = [controls[args.draws, i] for i in range(3)]
            require(sum(d["evaluations"] for d in result["logits"]) == result["calls"], "Logit count")
            for file in (__file__, *coordinates.FILES):
                value = pin(file)["sha256"]
                require(result["archive"].setdefault(name(file), value) == value, "Changed source")
            with args.output.open("x") as out:
                print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=out)
            return result["calls"], result["logits"]
        first.origin(args.source, prior)
        progress = initial.analyze(args.source, partial=True)
        if args.mode == "check":
            return progress
        require(progress.get("status") == "incomplete", "Finished trajectory")
        return carry.resume("pilot", args.source, args.output, args.seconds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "resume", "check", "review"))
    parser.add_argument("parent", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--draws", type=int, required=True)
    parser.add_argument("--seconds", type=int, default=20500)
    args = parser.parse_args()
    require(args.draws > 6 and 0 < args.seconds <= 23000 and
            (args.output or args.mode in ("prepare", "check")), "Invalid segment")
    print(run(args))
