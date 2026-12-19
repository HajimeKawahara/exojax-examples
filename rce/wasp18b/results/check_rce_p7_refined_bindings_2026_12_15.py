"""Check both explicit solver bindings when a new pressure grid is constructed."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import check_rce_p7_pressure_bindings_2026_12_15 as base
from check_rce_p7_pressure_bindings_2026_12_15 import ROOT, SOLVER, pin, require, trial

CHECK = base.runtime


def runtime(layers, control, first, last):
    """Require one initial solver on the original grid and two on refined grids."""
    require(layers in trial.LAYERS, "Unknown pressure grid")
    if layers == 32:
        return CHECK(control, first, last)
    try:
        CHECK(control, first, last)
    except ValueError as error:
        require(str(error) == "Changed pressure bindings", "Unrelated runtime mismatch")
    else:
        raise ValueError("Missing independent solver for the refined grid")

    def column(record):
        adapter = record["execution_adapter"]
        bindings = adapter["bindings"]
        expected = control["execution_adapter"]["bindings"][0]
        # variant_column builds a new column with base.ckd. Check both
        # bindings before applying the original derivative checks to it.
        require(len(bindings) >= 2 and expected["function"] == SOLVER
                and bindings[:2] == [expected, expected], "Different base or refined CKD solver")
        return dict(record, execution_adapter=dict(adapter, bindings=bindings[1:]))

    audit = CHECK(control, column(first), column(last))
    return dict(audit, model=[SOLVER, *audit["model"]], complete=[SOLVER, *audit["complete"]],
                original_comparison_passed=False, stopped_check="Changed pressure bindings")


def analyze(paths):
    require(2 <= len(paths) <= len(trial.LAYERS), "Include the original and refined runs")
    order = iter(trial.LAYERS[:len(paths)])

    def validate(*records):
        return runtime(next(order), *records)

    with patch.object(base, "runtime", validate):
        result = base.analyze(paths)
    require(next(order, None) is None and base.runtime is CHECK, "Incomplete pressure review")
    for s, n in zip(result["states"], trial.LAYERS[:len(paths)], strict=True):
        require(s["layers"] == n, "Different pressure order")
    result["archive"][str(Path(__file__).resolve().relative_to(ROOT))] = pin(__file__)["sha256"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.paths)
    if args.receipt:
        with args.receipt.open("x") as stream:
            print(json.dumps(dict(result, source=pin(args.paths[-1])), indent=2, sort_keys=True, allow_nan=False),
                  file=stream)
    if args.output:
        require(result["complete"], "Incomplete pressure series")
        with args.output.open("x") as stream:
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), file=stream)
    print(result["comparisons"], result["states"][-1]["source_change"])
