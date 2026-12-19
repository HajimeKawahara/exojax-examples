"""Alternate the two matrix policies in one process at the same P7 requests."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

import compare_rce_p7_pilot_matrix_2026_12_15 as first
from compare_rce_p7_pilot_matrix_2026_12_15 import ROOT, measure, pin, require, trial, verify

REFERENCE = ROOT/"mceg/studies/wasp18b/pilot_matrix.json"
CURRENT = measure.current.solve
NOMINAL = measure.current.SOLVE


def setup():
    prepared, original = first.setup()
    record = json.loads(REFERENCE.read_text())
    indices = [row["index"] for row in record["tested"]]
    require(indices == [r[1] for r in prepared[-1]] and len(indices) == 6 and not record["failures"]
            and record["original"] == original[1], "Different matrix comparison")
    prepared[2].extend(map(pin, (REFERENCE, __file__)))
    return prepared, original


def paired(cases):
    positions = iter(enumerate(cases))

    def run(seed, p, forward, native, internal, checkpoint):
        i, (_, _, point) = next(positions)
        require(np.array_equal(p, point), "Order changed")
        sequence = [("nominal", NOMINAL), ("current", CURRENT)]
        if i % 2:
            sequence.reverse()
        times, results = [], {}
        if not i:
            results["warm"] = CURRENT(seed, p, forward, native, internal, checkpoint)
        for name, solver in sequence:
            checkpoint(name)
            begin = perf_counter()
            results[name] = solver(seed, p, forward, native, internal, checkpoint)
            times.append(dict(policy=name, seconds=perf_counter()-begin))
        return dict(results.pop("current"), comparison=results, times=times)

    return run


def count(row, current):
    matrix = sum(t["derivative"] for t in row["path"])
    return dict(values=len(row["path"])-matrix, matrices=matrix+int(current)+1)


def review(path, prepared, original):
    audit = first.review(path, prepared, original)
    seed = prepared[1]
    rows = list(map(json.loads, path.read_text().splitlines()))
    saved = rows[0]["report"]["internal_flux"]
    elapsed = []
    require(audit["roots"] == 6 and audit["failures"] == 0, "Missing paired roots")
    for i, (record, row) in enumerate(zip(audit["tested"], rows[1:-1], strict=True)):
        runs, timing = row["comparison"], row["times"]
        require(set(runs) == ({"warm", "nominal"} if i == 0 else {"nominal"})
                and [t["policy"] for t in timing] == ["nominal", "current"][::1-2*(i % 2)]
                and all(0. < t["seconds"] < 25500. for t in timing), "Changed timing design")
        old = runs["nominal"]
        ref = original[0][record["index"]]
        require(record["repeat"]["comparison"]["passed"] and old["path"] == ref["path"]
                and np.array_equal(old["parameters"], ref["parameters"]), "Changed nominal path")
        trial.audit.audit.recovery.root(old, np.asarray(row["parameters"]), seed, saved)
        if not i:
            require(all(row[k] == v for k, v in runs["warm"].items()), "Warm repeat changed")
        result = first.chords.reference.audit.comparison(old, row, exact=False)
        require(result["passed"], "Different solution")
        record.update(pair=result, times=timing,
                      calls=dict(current=count(row, True), nominal=count(old, False)))
        elapsed.append([r["seconds"] for r in sorted(timing, key=lambda t:t["policy"])])
    new, prior = np.array(elapsed).T
    return dict(audit, schema="exojax.p7-paired-times/1",
                scope="One warm repeat. Six alternating pairs in one session from predictor to final derivative.",
                total_seconds=dict(current=float(new.sum()), nominal=float(prior.sum())),
                paired_ratio=(new/prior).tolist(), includes_spectra=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "review"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    prepared, original = setup()
    with patch.object(trial, "SETUP", lambda: prepared):
        if args.mode == "run":
            with patch.object(measure.current, "solve", paired(prepared[-1])):
                trial.run(args.path)
        elif args.mode == "review":
            result = review(args.path, prepared, original)
            with args.output.open("x") as out:
                print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=out)
            print(result["total_seconds"], result["paired_ratio"])
        else:
            for item in trial.setup(True)[2]:
                verify(item)
            print([case[1] for case in prepared[-1]])
