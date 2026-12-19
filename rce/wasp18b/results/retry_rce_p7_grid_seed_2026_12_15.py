"""Check the original grid trial before and after binding its three evaluators."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import analyze_rce_p7_grid_seed_2026_12_15 as audit
from analyze_rce_p7_grid_seed_2026_12_15 import ROOT, measure, pin, require, verify

FAILED = {
    "results/rce_p7_grid_seed_2026_12_15.log": "9a4c657f67a2ce487abc42c9fa7dc850d232b01babb18d71d825afb240100837",
    "results/rce_p7_grid_seed_2026_12_15.jsonl": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
}
SETUP = measure.setup
FUNCTIONS = ("make_device_rce_solver.<locals>.solve", "prepare.<locals>.local",
             "prepare.<locals>.<lambda>", "make_entropy_evaluator.<locals>.evaluate")


def startup(control):
    adapter = control["execution_adapter"]
    bindings = adapter["bindings"]
    tables = bindings[0]["tables"]
    require(len(tables) == 8 and bindings == [dict(function=name, tables=tables)
            for name in FUNCTIONS], "Changed reference bindings")
    return dict(control, execution_adapter=dict(adapter, bindings=bindings[:1]))


def setup(before=False):
    predict, base, inputs, meta, cases = SETUP()
    for path, digest in FAILED.items():
        item = pin(ROOT/path)
        require(item["sha256"] == digest, "Changed first trial")
        inputs.append(item)
    inputs.extend(map(pin, (__file__, audit.__file__)))
    runtime = startup(meta["runtime"])
    if before:
        meta = dict(meta, runtime=runtime)
    return predict, base, inputs, meta, cases


def run(path):
    # Only the solver exists at the initial check. Both archived reports
    # include all four bindings and must match the full reference unchanged.
    with patch.object(measure, "setup", lambda: setup(before=True)):
        measure.measure(path)


def review(path, partial):
    with patch.object(measure, "setup", setup):
        return audit.analyze(path, partial=partial)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "review"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "run":
        run(args.path)
    elif args.mode == "review":
        result = review(args.path, not args.output)
        if args.output:
            with args.output.open("x") as stream:
                print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True), file=stream)
        print([(r["group"], r["index"], r.get("iterations", r.get("error"))) for r in result["tested"]])
    else:
        _, _, files, meta, cases = setup(True)
        for item in files:
            verify(item)
        print(len(files), len(cases), len(meta["runtime"]["execution_adapter"]["bindings"]))
