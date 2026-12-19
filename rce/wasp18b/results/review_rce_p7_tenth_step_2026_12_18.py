"""Audit the recorded half steps without removing the observations from the comparison plan."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import check_rce_p7_tenth_step_2026_12_18 as trial
from check_rce_p7_tenth_step_2026_12_18 import digest, name, require

fixed = trial.paired.fixed


def boundaries(path):
    """Check any interrupted work after the last complete spectral batch."""
    rows = fixed.carry.read_rows(path)
    history = []
    fixed.carry.lineage(rows[0], rows)
    while "continuation" in rows[0]:
        link = rows[0]["continuation"]
        parent = fixed.verify(link["parent"])
        old = fixed.carry.read_rows(parent)
        offset = link["last_resolved"] + 1
        tail = old[offset:]
        require([r["event"] for r in tail] in ([], ["batch"], ["batch", "root"]),
                "Unexpected interruption")
        for i, row in enumerate(tail, offset):
            require(row == dict(rows[i], elapsed_s=row["elapsed_s"]), "Changed repeated measurement")
        history.append(dict(source=name(parent), repeated=[r["event"] for r in tail],
                            spectra=sum(len(r["points"]) for r in old if r["event"] == "resolved")))
        rows = old
    return history[::-1]


def review(path):
    design = trial.prepare()
    (meta, plan, files), _, _, _ = design

    # The conditional audit redacts its own output before returning it.
    def experiment():
        return meta, plan.copy(), files

    with patch.multiple(fixed, SCOPE=trial.SCOPE, experiment=experiment), fixed.active(), \
            trial.restart(plan, trial.CUT, np.array(plan["initial_logits"])):
        report = fixed.review(path)
        require("observed" not in report["settings"] and dict(report["settings"], observed=plan["observed"]) == plan,
                "Changed settings in public report")
        result = trial.compare(path, design, report)
    result["segments"] = boundaries(path)
    result["archive"][name(__file__)] = digest(__file__)
    require(result["archive"][name(path)] == digest(path), "Changed completed segment")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = review(args.source)
    if args.output:
        with args.output.open("x") as stream:
            print(json.dumps(data, sort_keys=True, allow_nan=False, indent=2), file=stream)
    print(data["calls"], data["full_turns"], data["moving_draws"], data["segments"])
