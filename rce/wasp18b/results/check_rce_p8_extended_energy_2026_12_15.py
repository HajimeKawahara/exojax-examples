"""Use the certified 122-layer secant result for the independent dense matrix."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import check_rce_p8_candidate_energy_2026_12_15 as energy
from restart_rce_p8_pressure_2026_12_15 import ROOT, pin, read, require, tag, verify


BASE = ROOT/("results/rce_p8_"+tag(energy.LAYERS)+"_p7_root.json")
PROOF = BASE.with_name(BASE.stem+"_audit.json")
FILES = [*energy.FILES, __file__, ROOT/"results/extend_rce_p8_corrections_2026_12_15.py",
         ROOT/"results/continue_rce_p8_corrections_2026_12_15.py",
         ROOT/"results/restart_rce_p8_pressure_2026_12_15.py"]


def review():
    archive = {}
    status = ROOT/(energy.PREFIX+"_status.json")
    d = read(status)
    plan = read(verify(d["plan"]))
    require(d["status"] == "complete" and d["completed_stages"] == ["a", "a_audit"]
            and plan["drivers"]["review"] == pin(__file__), "Incomplete run")
    path, proof = energy.receipts.paired(energy.PREFIX, "a", archive)
    result = energy.audit(path)
    require(all(proof[k] == v for k, v in result.items()), "Changed audit")
    for entry in (pin(status), d["plan"], *plan["inputs"], *result.pop("inputs")):
        key = str(verify(entry).relative_to(ROOT))
        require(archive.setdefault(key, entry["sha256"]) == entry["sha256"], "Conflicting inputs")
    return dict(schema=energy.SCHEMA, archive=archive, model=read(energy.SERIES)["model"], layers=energy.LAYERS,
                scope="Dense response and local energy dynamics on the verified 122-layer secant solution.",
                prior_verified=False, hmc_ready=False, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("controls", "run", "audit", "review"), required=True)
    parser.add_argument("--branch", choices=("a",))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--max-seconds", type=float, default=7200)
    args = parser.parse_args()
    with patch.multiple(energy, BASE=BASE, PROOF=PROOF, FILES=FILES):
        if args.mode == "run":
            energy.execute(args, energy.SCHEMA, energy.run, FILES)
        else:
            if args.mode == "controls":
                a, _, _ = energy.anchor()
                result = energy.column.matched.controls(energy.column.anchor(energy.LAYERS))
                result["inputs"] = energy.checked.setup.unique_inputs([*result["inputs"], *a.inputs])
            elif args.mode == "review":
                result = review()
            else:
                result = dict(energy.audit(args.source), status="complete", hmc_ready=False)
            with args.output.open("x") as out:
                print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=out)
            print(result.get("thermal", result.get("controls_passed")))
