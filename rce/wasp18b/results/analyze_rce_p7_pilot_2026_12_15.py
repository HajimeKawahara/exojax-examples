"""Check the nominal P7 pilot from the original input through every tree leaf."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import continue_rce_p7_2026_12_15 as continuation
import _rce_p7_energy_2026_12_15 as energy
import numpy as np

import analyze_rce_p7_recovery_2026_12_15 as recovery
import run_rce_p7_pilot_2026_12_15 as trial
import trajectory_audit
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify


def check_requests(replays, bank, settings):
    requests = {}
    require(len(replays) == len(settings["starts"]), "Missing start")
    for i, replay in enumerate(replays):
        require(all(tuple(p) in bank for p in replay["visited"]), "Unmeasured position")
        if replay["status"] == "pending":
            point = tuple(replay["requested"])
            require(point not in bank, "Missed an exact evaluation")
            requests.setdefault(point, []).append(i)
    return requests


def replay(history, completed):
    """A missing position must be exactly the next one used on the final pass."""
    for batch in history:
        for trial_run, final in zip(batch, completed, strict=True):
            if trial_run["status"] == "complete":
                require(trial_run == final, "Changed completed trajectory")
                continue
            visits = trial_run["visited"] + [trial_run["requested"]]
            actual = final["visited"] + ([final["requested"]] if final["status"] == "pending" else [])
            require(visits == actual[:len(visits)] and trial_run["events"] == final["events"][:len(trial_run["events"])],
                    "Inconsistent trajectory prefix")


def analyze(source, partial):
    meta, settings, inputs = trial.experiment()
    data = continuation.read_rows(source)
    rows = iter(data)
    initial = next(rows)
    report = initial["report"]
    parents = continuation.lineage(initial, data)
    require(initial["event"] == "model" and report["inputs"] == inputs and initial["settings"] == settings
            and all(report[k] == meta[k] for k in ("manifest", "runtime", "sigma", "parameters",
                "prior_lower", "prior_upper", "observation_sha256", "internal_flux")), "Invalid pilot setup")
    seed = tuple(map(np.array, (initial["x"], report["parameters"], initial["q"], initial["matrix"], initial["mask"])))
    nominal = read(trial.job.setup.NOMINAL)["evaluations"][0]
    require(report["control"] == trial.job.control(SimpleNamespace(internal_flux=report["internal_flux"]),
            nominal, seed), "Wrong nominal anchor")
    bank, states, history = {}, [], []
    model = read(trial.job.setup.SAVED)
    row = next(rows, None)
    while row and row["event"] == "batch":
        requests = check_requests(row["replay"], bank, settings)
        require(len(bank) == row["size"] and list(requests.values()) == row["chains"]
                and np.array_equal(list(requests), row["points"]), "Reordered positions")
        history.append(row["replay"])
        for point in requests:
            item = next(rows, None)
            if item is None and partial:
                break
            require(item is not None, "Missing physical root")
            states.append(recovery.root(item, np.asarray(point), seed, report["internal_flux"]))
            states[-1]["energy"] = energy.rates(item, model)
        spectrum = next(rows, None)
        if spectrum is None and partial:
            row = None
            break
        require(spectrum and spectrum["event"] == "resolved" and np.array_equal(spectrum["points"], row["points"]),
                "Missing physical measurement")
        trial.accept(row["points"], spectrum["prediction"], spectrum["response"], spectrum["diagnostics"], bank)
        row = next(rows, None)
    completed, pending = trial.batch(settings, bank)
    replay(history, completed)
    if row is None and partial:
        return dict(status="incomplete", certified=len(states), spectra=len(bank), pending=len(pending),
                    requests=[len(r["visited"]) for r in completed])
    require(row and row["event"] == "complete" and next(rows, None) is None and not pending
            and len(states) == len(bank) == row["evaluations"] and completed == row["runs"]
            and row["report"]["inputs"] == inputs and all(row["report"][k]["restored"] for k in
                ("execution_adapter", "merged_continuation_execution", "diffgrid_compatibility",
                 "coefficient_compatibility")), "Incomplete or changed pilot")
    trees = [trajectory_audit.check(settings, i, r, bank) for i, r in enumerate(completed)]
    require(set(bank) == {tuple(p) for r in completed for p in r["visited"]}, "Unmatched response")
    draws = [t for run in trees for t in run if t["phase"] == "draw"]
    archive = {}
    for item in [*inputs, *parents, *map(pin, (__file__, source, trajectory_audit.__file__,
            continuation.__file__, *energy.FILES)), report["manifest"]]:
        key = str(verify(item).relative_to(ROOT))
        require(archive.setdefault(key, item["sha256"]) == item["sha256"], "Stale input")
    return dict(schema="exojax.rce-p7-pilot/1", archive=archive,
        scope="Short noisy synthetic integrations from three starts. No posterior or mixing estimate.",
        independent_states=len(bank), states=states, trajectories=trees, settings=settings,
        linear_energy=energy.summarize([s["energy"] for s in states]),
        calls=sum(len(r["visited"]) for r in completed), final_segment_s=row["elapsed_s"],
        moving_draws=sum(r["moved"] for r in draws), depth_limited_draws=sum(r["depth_limited"] for r in draws),
        maximum_position_error=max(t["maximum_position_error"] for r in trees for t in r),
        maximum_reverse_error=max(t["reverse_error"] for r in trees for t in r),
        maximum_balance=max(s["balance"] for s in states),
        maximum_defect=max(s["defect"] for s in states), minimum_margin=min(s["margin"] for s in states),
        observed_fit=False, numerical_replay_passed=True, hmc_ready=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = analyze(args.source, partial=args.output is None)
    if args.output is None:
        print({k: v for k, v in report.items() if not isinstance(v, (dict, list))})
    else:
        with args.output.open("x") as f:
            print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False), file=f)
