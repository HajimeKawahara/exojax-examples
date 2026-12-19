"""Repeat synthetic requests where the nominal chord is locally noncontractive."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import analyze_rce_p7_pilot_2026_12_15 as pilot
import analyze_rce_p7_chords_2026_12_15 as chords
import retry_rce_p7_grid_seed_2026_12_15 as trial
from retry_rce_p7_grid_seed_2026_12_15 import ROOT, measure, pin, require, verify


PREFIX = dict(path=str(ROOT/"results/rce_p7_pilot_2026_12_15_part2.jsonl"),
              sha256="663232f32e4578d1e32d58a2610d4ec9a5ebb5f3d30eaf50bf687fb4afaad4f9")
ORIGINAL = trial.SETUP


def select(seed, roots):
    records = []
    for i, r in enumerate(roots):
        active = np.asarray(r["native"]["convective_mask"])
        radius = chords.reference.radius(seed[3], r["jacobian"], active)
        require(np.isfinite(radius), "Invalid nominal radius")
        records.append(dict(index=i, parameters=r["parameters"], nominal_radius=radius,
                            steps=len(r["path"]), maximum_step_K=max(v["error_K"] for v in r["path"])))
    return records, [r["index"] for r in records if r["nominal_radius"] >= 1.]


def setup():
    _, _, files, meta, _ = ORIGINAL()
    path = verify(PREFIX)
    checked = pilot.analyze(path, partial=True)
    rows = pilot.continuation.read_rows(path)
    first = rows[0]
    report = first["report"]
    seed = tuple(map(np.array, (first["x"], report["parameters"], first["q"], first["matrix"], first["mask"])))
    files.extend([PREFIX, *pilot.continuation.lineage(first, rows), *report["inputs"],
                  *map(pin, (__file__, pilot.__file__, chords.__file__, chords.reference.__file__))])
    roots = [r for r in rows if r["event"] == "root"]
    require(checked["certified"] == checked["spectra"] == len(roots) == 66
            and rows[-1]["event"] == "resolved" and all(report[k] == meta[k] for k in measure.KEYS),
            "Invalid physical prefix")
    records, indices = select(seed, roots)
    cases = [("repeat", i, np.asarray(roots[i]["parameters"])) for i in indices]
    for _, i, p in cases:
        x, mask = measure.current.predict(seed, p)
        require(not mask.any() and np.array_equal(x, roots[i]["path"][0]["x"]), "Changed predictor")
    require(indices, "No diagnostic points")
    return (measure.current.predict, seed, files, meta, cases), (roots, records)


def compare(seed, row, old):
    require(row["parameters"] == old["parameters"] and row["path"][0]["x"] == old["path"][0]["x"],
            "Different point or initial temperature")
    result = chords.compare(seed, row)
    check = chords.reference.audit.comparison(row, old, exact=False)
    return dict(result, comparison=check, maximum_step_K=max(v["error_K"] for v in row["path"]))


def review(path, setup_args, reference):
    data = trial.review(path, False)
    roots, records = reference
    raw = pilot.continuation.read_rows(path)[1:-1]
    for result, row in zip(data["tested"], raw, strict=True):
        if not result["failed"]:
            result["repeat"] = compare(setup_args[1], row, roots[result["index"]])
    return dict(data, schema="exojax.pilot-matrix/1", original=records,
                scope="All noncontractive nominal radii in the first 66 certified synthetic requests.",
                trajectories_changed=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "review"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    prepared, old = setup()
    with patch.object(trial, "SETUP", lambda: prepared):
        if args.mode == "run":
            trial.run(args.path)
        elif args.mode == "review":
            result = review(args.path, prepared, old)
            if args.output:
                with args.output.open("x") as stream:
                    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), file=stream)
            print(result["roots"], result["failures"], [r["index"] for r in result["tested"]])
        else:
            _, _, files, meta, cases = trial.setup(True)
            for item in files:
                verify(item)
            print(len(files), [i for _, i, p in cases])
