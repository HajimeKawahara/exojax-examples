"""Extend a certified 122-layer path from the original NumPyro key.

The first turn supplies its complete measured prefix including discarded
positions. A missing leaf always suspends the path for a physical evaluation.
Only the capture and physical commands need the original atmosphere archive.
"""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import replay_rce_p8_requests_2026_12_15 as sampler
import replay_rce_p8_turning_path_2026_12_16 as previous
from replay_rce_p8_requests_2026_12_15 import ROOT, STUDY, digest, name, require, reviewed


REPORT = STUDY/"continued_turn.json"
REQUESTS = STUDY/"requests_continued_turn.json"
SCOPE = "Continuation of the measured 122-layer candidate path with fixed independent errors."
PREFIX = "continued_turn_2026_12_18_122_"


def prefix(parent, plan, state):
    """Only the final count summary of the shorter trial may be superseded."""
    first = parent["run"]
    require(parent["settings"] == dict(plan, draws=1) and plan["draws"] > 1
            and first["status"] == "complete" and first["events"][-1]["event"] == "complete"
            and state["events"][:len(first["events"])-1] == first["events"][:-1]
            and state["visited"][:len(first["visited"])] == first["visited"], "Different original path")


def verify(plan, measured, state):
    bank = {tuple(p): (f, j) for p, f, j in measured}
    trees = sampler.trajectory_audit.check(plan, 0, state, bank)
    weights = sampler.selection.check(plan, 0, state, bank)
    require(len(trees) == plan["draws"] and len(bank) == len(measured)
            and len(measured) == 1+sum(t["steps"] for t in trees), "Incomplete measured path")
    for tree, choice in zip(trees, weights["checks"], strict=True):
        require((tree["retained"], tree["moved"], tree["steps"]) ==
                (choice["retained"], choice["moving"], choice["choices"]), "Changed choice")
    return trees, weights


def advance(mode, count, repeats, draws):
    import check_rce_p8_turning_path_2026_12_16 as driver

    pilot, metric, settings = driver.initial()
    parent, compact = reviewed(previous.REPORT), reviewed(previous.REQUESTS)
    require(parent["settings"] == settings and parent["layers"] == driver.N
            and parent["tree"]["turned"] and not parent["tree"]["depth_limited"]
            and previous.check(compact, parent) == compact["replay"], "Unverified starting path")
    archive = parent["archive"].copy()
    for key, value in pilot["archive"].items():
        require(archive[key] == value, "Changed starting column")
    for path in (previous.REPORT, previous.REQUESTS, previous.__file__, __file__):
        require(archive.setdefault(name(path), digest(path)) == digest(path), "Changed continuation input")
    plan = dict(settings, draws=draws)
    pilot = dict(pilot, archive=archive)
    saved = []
    for row in parent["measurements"]:
        file = ROOT/(driver.retry.BASE+row["tag"]+"_p7.npz")
        require(digest(file) == archive[name(file)] and row["score"]["passed"], "Changed physical input")
        with np.load(file) as z:
            saved.append((z["parameters"][0], z["prediction"][0], z["spectral_jacobian"]))
    original = driver.path.replay

    def replay(settings, measured):
        require(settings == plan and all(np.array_equal(x, y) for x, y in
                zip(measured[0], saved[0], strict=True)), "Changed initial response")
        state = original(plan, saved+measured[1:])
        prefix(parent, plan, state)
        return state

    def check(settings, measured, state):
        return verify(settings, saved+measured[1:], state)

    with patch.multiple(driver, initial=lambda: (pilot, metric, plan), PREFIX=PREFIX, SCOPE=SCOPE), \
            patch.multiple(driver.path, replay=replay, verify_tree=check):
        result = driver.advance(mode, count, repeats)
    if result.get("status") == "complete":
        result["measurements"][:1] = parent["measurements"]
        result["trees"] = result.pop("tree")
        require(result["trees"][0] == parent["tree"] and result["selection"]["checks"][0] ==
                parent["selection"]["checks"][0], "Different selection on the original tree")
        result.update(schema="exojax.p8-continued-turn/1", prefix_identical=True, parent_stops=parent["stops"])
    return result


def compact(capture):
    proof, parent, old = map(reviewed, (REPORT, previous.REPORT, previous.REQUESTS))
    if capture:
        with patch.object(previous, "REPORT", REPORT):
            data = previous.capture(proof)
        data.update(case="continued_turn", scope=SCOPE)
        for file in (__file__, previous.REPORT, previous.REQUESTS):
            data["archive"][name(file)] = digest(file)
    else:
        data = reviewed(REQUESTS)
    prefix(parent, proof["settings"], proof["run"])
    require(proof["schema"] == "exojax.p8-continued-turn/1" and proof["layers"] == 122
            and proof["prefix_identical"] and data["case"] == "continued_turn"
            and all(data["archive"][name(f)] == digest(f) for f in
                    (REPORT, previous.REPORT, previous.REQUESTS, previous.__file__, __file__))
            and data["settings"] == dict(proof["settings"], observed=[0.]*121)
            and data["runs"] == [proof["run"]] and data["responses"][:len(old["responses"])] == old["responses"]
            and [r["point"] for r in data["responses"]] == proof["run"]["visited"], "Wrong continuation")
    result = sampler.replay(data, dict(proof, trajectories=[proof["trees"]], selection=[proof["selection"]]))
    if capture:
        save(REQUESTS, dict(data, replay=result))
    else:
        require(result == data["replay"], "Different replay counts")
    return result


def save(path, data):
    with path.open("x") as out:
        print(json.dumps(data, sort_keys=True, allow_nan=False), file=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "prepare", "review", "capture", "replay"))
    parser.add_argument("--count", type=int)
    parser.add_argument("--repeat", action="append", type=int, default=[])
    parser.add_argument("--draws", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    require(not args.output or args.mode == "review", "Only a completed review can save a report")
    if args.mode in ("capture", "replay"):
        require(args.count is None and not args.repeat, "Use the measured path")
        print(compact(args.mode == "capture"))
    else:
        require(args.count is not None and args.draws >= 2, "Specify count and at least two draws")
        data = advance(args.mode, args.count, args.repeat, args.draws)
        if args.output:
            save(args.output, data)
        print({k: data[k] for k in ("prepared", "tag", "status", "requested", "trees", "stops") if k in data})
