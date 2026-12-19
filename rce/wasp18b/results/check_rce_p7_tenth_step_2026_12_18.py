"""Repeat the three tenth P7 transitions at half the step, keeping every starting state and key."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import compare_rce_p7_steps_2026_12_16 as pair
from compare_rce_p7_steps_2026_12_16 import STUDY, digest, logits, name, paired, require, restart, reviewed


CONTROL = STUDY/"fixed_10.json"
REQUESTS = STUDY/"requests_fixed_10.json"
SCOPE = "Replay draw ten at step 0.48 and repeat with step 0.24 from the same phase space points."
CUT = 9


def prepare():
    proof, data = reviewed(CONTROL), reviewed(REQUESTS)
    old = data["settings"]
    meta, plan, files = paired.fixed.experiment()
    settings = {k: v for k, v in old.items() if k not in ("continued_from", "extension")}
    require(settings == dict(plan, observed=[0.]*121, draws=CUT+1) and old["step_size"] == .48
            and all(paired.fixed.pin(item["path"]) == item for item in
                    (old["continued_from"], old["extension"]["first"]))
            and data["archive"][name(CONTROL)] == digest(CONTROL) and data["replay"]["exact_events"]
            and proof["numerical_replay_passed"] and proof["prefix_identical"]
            and proof["kernel_sha256"] == data["kernel_sha256"] == digest(logits.hmc_util.__file__),
            "Different P7 trial")
    bank = {tuple(r["point"]): (np.array(r["residual"]), np.array(r["jacobian"])) for r in data["responses"]}
    require(len(bank) == proof["calls"] == 219, "Missing measurements")
    starts, z, tests, first = [], [], [], []
    for i, run in enumerate(data["runs"]):
        check, trace = logits.record(old, i, bank)
        require(check == run, "Different ten-draw path")
        starts.append(run["events"][CUT]["theta"])
        z.append(trace[proof["trajectories"][i][CUT-1]["retained"]])
    plan.update(starts=starts, initial_logits=np.array(z).tolist(), preceding_draws=CUT, step_size=.24)
    full = dict(plan, observed=old["observed"], step_size=.48)
    with restart(plan, CUT, z):
        for i, run in enumerate(data["runs"]):
            trial = pair.transition(full, i, bank, *pair.isolate(run, CUT))
            tree = proof["trajectories"][i][CUT]
            require(all(trial["tree"][k] == tree[k] for k in ("steps", "directions", "turned", "acceptance"))
                    and abs(trial["tree"]["maximum_energy_error"]-tree["maximum_energy_error"]) < 1.e-8,
                    "Different restart")
            tests.append(trial)
            half = paired.pilot.advance(dict(full, step_size=.24), bank, i)
            require(half["status"] == "pending" and half["visited"] == [starts[i]], "Unexpected request")
            first.append(half["requested"])
    files.extend(map(paired.fixed.pin, (CONTROL, REQUESTS, __file__, paired.__file__, pair.__file__, logits.__file__)))
    return (meta, plan, files), bank, tests, first


def compare(path, design, report):
    (_, plan, _), bank, tests, first = design
    rows = paired.fixed.carry.read_rows(path)
    fresh, comparisons = {}, []
    for r in rows:
        if r["event"] == "resolved":
            paired.fixed.trial.accept(r["points"], r["prediction"], r["response"], r["diagnostics"], fresh)
    require(rows[0]["settings"] == plan and rows[-1]["event"] == "complete", "Different measurement")
    for i, (full, run) in enumerate(zip(tests, rows[-1]["runs"], strict=True)):
        start = tuple(plan["starts"][i])
        f, j = fresh[start]
        residual, original = bank[start]
        require(np.array_equal(f-plan["observed"], residual) and np.array_equal(j, original)
                and run["visited"][1] == first[i], "Changed first response")
        half = pair.transition(plan, i, fresh, *pair.isolate(run, 0))
        require(full["starting_state"] == dict(half["starting_state"], step_size=.48)
                and half["tree"]["retained"] == report["trajectories"][i][0]["retained"], "Changed draw")
        comparisons.append(dict(full=full, half=half, matched=pair.same_time(full, half)))
    return dict(report, schema="exojax.p7-tenth-step/1", pairs=comparisons, posterior_validated=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "check", "resume", "review"))
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seconds", type=int, default=20500)
    args = parser.parse_args()
    require(0 < args.seconds <= 21500 and (args.source or args.mode == "plan")
            and (args.output or args.mode not in ("review", "resume")), "Invalid segment")
    design = prepare()
    setup, _, tests, first = design
    _, plan, _ = setup
    with patch.multiple(paired.fixed, SCOPE=SCOPE, experiment=lambda: setup), \
            paired.fixed.active(args.seconds if args.mode == "run" else None), \
            restart(plan, CUT, np.array(plan["initial_logits"])):
        if args.mode == "plan":
            print([t["tree"]["maximum_energy_error"] for t in tests], first)
        elif args.mode == "run":
            paired.fixed.initial.run(args.source)
        elif args.mode == "review":
            result = compare(args.source, design, paired.fixed.review(args.source))
            with args.output.open("x") as out:
                print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), file=out)
            print(result["calls"], result["full_turns"], result["moving_draws"])
        else:
            check = paired.fixed.initial.analyze(args.source, partial=True)
            print(check["status"], check["certified"], check["spectra"])
            if args.mode == "resume":
                require(check["status"] == "incomplete", "Finished path")
                paired.fixed.carry.resume("pilot", args.source, args.output, args.seconds)
