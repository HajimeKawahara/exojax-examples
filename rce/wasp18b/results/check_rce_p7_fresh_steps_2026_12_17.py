"""Compare two fixed P7 steps using new keys at the original three starts."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import check_rce_p7_fixed_2026_12_15 as fixed
import compare_rce_p7_steps_2026_12_16 as paired
from compare_rce_p7_steps_2026_12_16 import STUDY, require, reviewed


SEEDS = [20270501, 20270502, 20270503]
REFERENCE = STUDY/"requests_fixed.json"
COMPARISON = STUDY/"step_pair.json"
SCOPE = "One fresh transition at each original fixed P7 start with matched random keys."


def design(step):
    meta, plan, files = fixed.experiment()
    old = reviewed(REFERENCE)
    pairs = reviewed(COMPARISON)
    require(plan["step_size"] == .48 and step in (.24, .48) and not set(SEEDS).intersection(plan["seeds"])
            and dict(plan, observed=[0.]*121) == old["settings"] and old["replay"]["exact_events"]
            and len(pairs["pairs"]) == 3 and all(r["half"]["tree"]["step_size"] == .24 for r in pairs["pairs"]),
            "Different proposal or comparison")
    sources = (REFERENCE, COMPARISON, paired.__file__, paired.logits.__file__, __file__)
    return meta, dict(plan, seeds=SEEDS, step_size=step), [*files, *map(fixed.pin, sources)]


def review(path):
    result = fixed.review(path)
    rows = fixed.carry.read_rows(path)
    plan = rows[0]["settings"]
    fresh = {}
    for row in rows:
        if row["event"] == "resolved":
            fixed.trial.accept(row["points"], row["prediction"], row["response"], row["diagnostics"], fresh)
    old = reviewed(REFERENCE)
    x = np.array(plan["starts"])
    z = np.log(x-plan["lower"])-np.log(plan["upper"]-x)
    transitions = []
    for i, run in enumerate(rows[-1]["runs"]):
        start = run["visited"][0]
        require(old["runs"][i]["visited"][0] == start, "Different logit round trip")
        ref, = [r for r in old["responses"] if r["point"] == start]
        f, j = fresh[tuple(start)]
        require(np.array_equal(f-plan["observed"], ref["residual"]) and np.array_equal(j, ref["jacobian"]),
                "Changed starting measurement")
        t = paired.transition(dict(plan, initial_logits=z), i, fresh, *paired.isolate(run, 0))
        require(t["tree"]["retained"] == result["trajectories"][i][0]["retained"], "Different selection")
        transitions.append(t)
    return dict(result, schema="exojax.p7-fresh-step/1", transitions=transitions, posterior_validated=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "check", "resume", "review"))
    parser.add_argument("step", type=float, choices=(.24, .48))
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seconds", type=int, default=20500)
    args = parser.parse_args()
    require(0 < args.seconds <= 21500 and (args.output or args.mode not in ("resume", "review")),
            "Invalid segment")
    setup = design(args.step)
    with patch.multiple(fixed, SCOPE=SCOPE, experiment=lambda: setup), \
            fixed.active(args.seconds if args.mode == "run" else None):
        if args.mode == "plan":
            print(SEEDS, setup[1]["step_size"], setup[1]["starts"])
        elif args.mode == "run":
            fixed.initial.run(args.path)
        elif args.mode == "check":
            status = fixed.initial.analyze(args.path, partial=True)
            print({k: status[k] for k in ("status", "certified", "spectra") if k in status})
        elif args.mode == "resume":
            fixed.carry.resume("pilot", args.path, args.output, args.seconds)
        else:
            report = review(args.path)
            with args.output.open("x") as out:
                print(json.dumps(report, allow_nan=False, sort_keys=True, indent=2), file=out)
            print(report["calls"], report["full_turns"], report["moving_draws"])
