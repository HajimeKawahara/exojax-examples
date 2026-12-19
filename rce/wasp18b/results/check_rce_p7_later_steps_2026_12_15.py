"""Repeat all later synthetic P7 requests with a noncontractive nominal correction."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import compare_rce_p7_pilot_matrix_2026_12_15 as earlier
from compare_rce_p7_pilot_matrix_2026_12_15 import ROOT, measure, pilot, pin, require, trial, verify


def select(source):
    (predict, seed, files, meta, _), (prefix, old) = earlier.setup()
    first = verify(earlier.PREFIX)
    rows = pilot.continuation.read_rows(source)
    original = pilot.continuation.read_rows(first)
    require(rows[1:len(original)] == original[1:]
            and pilot.continuation.model(rows[0]) == pilot.continuation.model(original[0]),
            "Different pilot prefix")
    roots = [r for r in rows if r["event"] == "root"]
    records, indices = earlier.select(seed, roots)
    require(records[:len(prefix)] == old, "Inconsistent first comparison")
    cases = [("later", i, np.asarray(roots[i]["parameters"])) for i in indices if i >= len(prefix)]
    for _, i, p in cases:
        x, mask = predict(seed, p)
        require(not mask.any() and np.array_equal(x, roots[i]["path"][0]["x"]), "Changed predictor")
        q = records[i]
        q["unchanged_mask"] = all(r["mask"] == roots[i]["native"]["convective_mask"] for r in roots[i]["path"])
        q["largest_update_K"] = float(np.max(abs(np.diff(np.exp([r["x"] for r in roots[i]["path"]]), axis=0))))
    require(cases, "No additional noncontractive positions")
    return (predict, seed, files, meta, cases), (roots, records)


def run(args):
    stored = pin(args.source)
    prepared, original = select(args.source)
    if args.mode == "plan":
        return [i for _, i, p in prepared[-1]]
    report = ROOT/"mceg/studies/wasp18b/pilot.json"
    pilot_record = json.loads(report.read_text())
    require(pilot_record["archive"][str(args.source.resolve().relative_to(ROOT))] == stored["sha256"]
            and pilot_record["numerical_replay_passed"] and pilot_record["independent_states"] == len(original[0])
            and pilot.analyze(args.source, partial=False)["states"] == pilot_record["states"],
            "Missing completed pilot")
    prepared[2].extend([stored, *map(pin, (report, __file__))])
    with patch.object(trial, "SETUP", lambda: prepared):
        if args.mode == "run":
            trial.run(args.path)
            return
        result = earlier.review(args.path, prepared, original)
    result.update(schema="exojax.p7-late-steps/1", scope="All noncontractive nominal radii after the first 66 requests.")
    with args.output.open("x") as stream:
        print(json.dumps(result, allow_nan=False, sort_keys=True, indent=2), file=stream)
    return result["roots"], result["failures"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "review"))
    parser.add_argument("source", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    require(args.mode != "review" or args.output, "Specify a new result path")
    print(run(args))
