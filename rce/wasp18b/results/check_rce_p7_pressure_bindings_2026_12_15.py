"""Validate the specific CKD bindings of the independent pressure calculation."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import analyze_rce_p7_pressure_2026_12_15 as original
from analyze_rce_p7_pressure_2026_12_15 import ROOT, pin, require, trial, verify

SOLVER = "make_device_rce_solver.<locals>.solve"
ENERGY = "make_entropy_evaluator.<locals>.evaluate"
EXPECTED = [SOLVER, "prepare_local_jacobian.<locals>.<lambda>", "operator.<locals>.residual",
            "operator.<locals>.<lambda>", ENERGY]


def runtime(control, first, last):
    """Compare the entire runtime after specifying the functions bound at each stage."""
    adapter = control["execution_adapter"]
    tables = adapter["bindings"][0]["tables"]

    def expected(functions):
        bindings = [dict(function=name, tables=tables) for name in functions]
        return dict(control, execution_adapter=dict(adapter, bindings=bindings))

    require(len(tables) == 8 and control == expected([SOLVER, "prepare.<locals>.local",
            "prepare.<locals>.<lambda>", ENERGY]), "Changed reference bindings")
    require(first == expected([SOLVER]) and last == expected(EXPECTED), "Changed pressure bindings")
    return dict(reference=[r["function"] for r in adapter["bindings"]], model=[SOLVER], complete=EXPECTED,
                tables=tables, original_comparison_passed=control == first == last)


def analyze(paths):
    inputs = list(map(pin, paths))
    checks = []
    for layers, path in zip(trial.LAYERS[:len(paths)], paths, strict=True):
        reference = trial.design(layers)[1]["runtime"]
        first, *_, last = map(json.loads, path.read_text().splitlines())
        checks.append(runtime(reference, first["report"]["runtime"], last["report"]["runtime"]))
    # The legacy audit assumes the nominal solve and the independent
    # derivative driver bind the same functions in the same order.
    with patch.object(original, "KEYS", tuple(k for k in original.KEYS if k != "runtime")):
        result = original.analyze(paths)
    for item in inputs:
        verify(item)
    result["archive"][str(Path(__file__).resolve().relative_to(ROOT))] = pin(__file__)["sha256"]
    return dict(result, runtime_checks=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--receipt", type=Path)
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
    print(result["replay"], result["comparisons"], result["states"][-1]["source_change"])
