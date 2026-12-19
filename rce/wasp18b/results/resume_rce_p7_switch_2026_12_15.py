"""Check both P7 designs before binding either group list to the shared runner."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import analyze_rce_p7_switch_2026_12_15 as audit
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require


trial = audit.trial
STOP = ROOT / "results/rce_p7_switch_2026_12_15_0.jsonl"


def checked():
    error = read(STOP)
    require(error["event"] == "failed" and error["error"] == "Changed test design",
            "Expected the initial setup stop before any physical request")
    saved, anchors, files = trial.inputs()
    groups = trial.GROUPS
    require(sorted(i for part in groups for g in part for i in g) == list(range(len(anchors)))
            and len(anchors) == 19, "Incomplete switch test")
    for part, count in zip(groups, (12, 9, 12), strict=True):
        design = [row for g in part for row in trial.points(
            saved["configuration"], [(i, anchors[i]) for i in g])]
        require(len({tuple(r[-1]) for r in design}) == len(design) == count,
                "Repeated or missing position")
    return saved, anchors, [*files, *map(pin, (STOP, STOP.with_suffix(".log"), __file__))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("check")
    run = modes.add_parser("run")
    run.add_argument("part", type=int, choices=range(3))
    run.add_argument("target", type=Path)
    review = modes.add_parser("review")
    review.add_argument("paths", type=Path, nargs="+")
    review.add_argument("--output", type=Path)
    args = parser.parse_args()
    selected = checked()
    with patch.object(trial, "inputs", lambda: selected):
        if args.mode == "run":
            trial.measure(args.part, args.target)
        elif args.mode == "review":
            result = audit.analyze(args.paths)
            if args.output:
                require(result["full_design"], "Incomplete record")
                with args.output.open("x") as f:
                    print(json.dumps(result, allow_nan=False, sort_keys=True, indent=2), file=f)
            print(result["consistent_on_fixed_anchors"], len(result["reproduced"]))
        else:
            with patch.multiple(trial.bank, inputs=trial.inputs, points=trial.points, GROUPS=trial.GROUPS):
                _, design, verified = trial.bank.inputs()
                print(len(design), len(verified))
