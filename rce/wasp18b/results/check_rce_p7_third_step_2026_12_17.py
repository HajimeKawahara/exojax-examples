"""Repeat the matched P7 transitions at one third of the original step."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import compare_rce_p7_steps_2026_12_16 as comparison
from compare_rce_p7_steps_2026_12_16 import STUDY, paired, require, restart, reviewed


ORIGINAL = paired.setup
CURVATURE = STUDY/"step_curvature.json"
SCOPE = "One step-0.16 draw per stream, retaining each original six-draw endpoint and key."


def setup():
    meta, plan, files, controls, _, screen = ORIGINAL()
    result = reviewed(CURVATURE)
    peak = result["tests"]["maximum"]
    require(result["all_first_derivatives_passed"] and not result["all_second_derivatives_passed"]
            and peak["point"] == max(screen, key=lambda r: r["affine"])["point"]
            and result["inverse_mass"] == plan["inverse_mass"] and result["step_size"] == .48
            and all(row["half_step_maximum"] > 4. > row["scaled_eigenvalues"][-1]/9.
                    for row in peak["estimates"]), "Changed step comparison")
    plan["step_size"] = .16
    files.extend(map(paired.fixed.pin, (CURVATURE, comparison.__file__, __file__)))
    # The same measured starts must request three fresh leaves.
    saved = reviewed(paired.BANK)
    bank = {tuple(r["point"]): (np.array(r["residual"]), np.array(r["jacobian"])) for r in saved["responses"]}
    first = []
    with restart(plan, 6, np.asarray(plan["initial_logits"])):
        for i in range(3):
            trial = paired.pilot.advance(dict(plan, observed=[0.]*121), bank, i)
            require(trial["status"] == "pending" and trial["visited"] == [plan["starts"][i]], "Changed request")
            first.append(trial["requested"])
    return meta, plan, files, controls, first, screen


def edges(path, result):
    rows = paired.fixed.carry.read_rows(path)
    settings, runs = rows[0]["settings"], rows[-1]["runs"]
    saved = reviewed(paired.BANK)
    bank = {}
    for row in rows:
        if row["event"] == "resolved":
            paired.fixed.trial.accept(row["points"], row["prediction"], row["response"], row["diagnostics"], bank)
    tests = []
    with restart(settings, 6, np.asarray(settings["initial_logits"])):
        for i, run in enumerate(runs):
            start = settings["starts"][i]
            f, j = bank[tuple(start)]
            ref, = [r for r in saved["responses"] if r["point"] == start]
            require(np.array_equal(f-settings["observed"], ref["residual"]) and np.array_equal(j, ref["jacobian"]),
                    "Changed initial response")
            test = comparison.transition(settings, i, bank, *comparison.isolate(run, 0))
            original = result["trajectories"][i][0]
            require(all(test["tree"][k] == original[k] for k in ("acceptance", "steps", "directions", "turned",
                    "moved", "step_size", "retained")) and abs(test["tree"]["maximum_energy_error"]
                    - original["maximum_energy_error"]) < 1.e-8, "Changed trajectory")
            tests.append(test)
    return tests


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "check", "resume", "review"))
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seconds", type=int, default=20500)
    args = parser.parse_args()
    require(0 < args.seconds <= 21500 and (args.source or args.mode == "plan")
            and (args.output or args.mode not in ("review", "resume")), "Invalid segment")
    with patch.multiple(paired, setup=setup, SCOPE=SCOPE):
        report = paired.measure(args)
    if args.mode == "review":
        report.update(schema="exojax.p7-third-step/1", transitions=edges(args.source, report))
        with args.output.open("x") as stream:
            print(json.dumps(report, sort_keys=True, allow_nan=False, indent=2), file=stream)
    if isinstance(report, dict):
        print({k: report[k] for k in ("status", "calls", "first", "certified", "spectra", "full_turns") if k in report})
