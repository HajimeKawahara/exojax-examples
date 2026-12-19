"""Apply the verified dynamic band binding to the two C482 checks."""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import _rce_p8_independent_2026_12_15 as bands
import analyze_rce_p8_front_2026_12_15 as review
from analyze_rce_p8_front_2026_12_15 import ROOT, pin, read, require, shifted, turn, verify


DRIVERS = {"front": shifted.trial, "turn": turn}
FILES = [__file__, bands.__file__, review.__file__, shifted.__file__]


def controls(kind):
    result = DRIVERS[kind].controls()
    result.update(experiment=kind, inputs=turn.checked.setup.unique_inputs([*result["inputs"], *map(pin, FILES)]))
    return result


def run(args, report, save):
    module = turn.dense.protocol
    original = module.independent_fluxes
    report["experiment"] = args.experiment
    with patch.object(module, "independent_fluxes", bands.reuse(original)):
        DRIVERS[args.experiment].run(args, report, save)
    require(module.independent_fluxes is original, "Unrestored flux routine")
    report["shared_execution_restored"] = True


def audit(path):
    saved = read(path)
    driver = {"turn": turn, "front": shifted}[saved["experiment"]]
    require(saved["shared_execution_restored"] and all(pin(f) in saved["inputs"] for f in FILES),
            "Changed flux execution")
    result = driver.audit(path)
    result["inputs"] = turn.checked.setup.unique_inputs([*result["inputs"], *map(pin, FILES)])
    return dict(result, shared_flux_checks=bands.validate(saved))


def analyze(kind):
    tag = kind+"_2026_12_15_shared"
    prefix = ROOT/"results"/("rce_p8_"+tag)
    plan = read(str(prefix)+"_plan.json")
    original = read(verify(plan["control"]))
    require(plan["options"] == ["--experiment", kind]
            and all(original[k] == v for k, v in json.loads(json.dumps(controls(kind))).items()),
            "Changed C482 trial")
    with patch.dict(review.PROTOCOLS, {kind: (tag, sys.modules[__name__])}):
        result = review.review(kind)
    source = read(str(prefix)+"_a.json")
    require(source["experiment"] == kind and pin(str(prefix)+"_plan.json") == read(str(prefix)+"_status.json")["plan"],
            "Changed C482 plan")
    return dict(result, shared_flux_checks=bands.validate(source))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("controls", "run", "audit", "review"), required=True)
    parser.add_argument("--experiment", choices=list(DRIVERS))
    parser.add_argument("--branch", choices=("a",))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--max-seconds", type=float, default=6300)
    args = parser.parse_args()
    if args.mode == "run":
        driver = DRIVERS[args.experiment]
        turn.execute(args, driver.SCHEMA, run, [*driver.FILES, *FILES])
    else:
        if args.mode == "review":
            result = analyze(args.experiment)
        else:
            result = controls(args.experiment) if args.mode == "controls" else audit(args.source)
            result.update(status="complete", hmc_ready=False)
        with args.output.open("x") as stream:
            print(json.dumps(result, indent=2, allow_nan=False), file=stream)
