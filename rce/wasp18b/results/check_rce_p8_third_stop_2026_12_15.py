"""Reproduce the blocked derivative at the third A request before any retry."""

import argparse
import json
from pathlib import Path

import numpy as np

import analyze_rce_p8_transition_retry_2026_12_15 as retry
import locate_rce_p8_threshold_2026_12_15 as locate
from analyze_rce_p8_transition_2026_12_15 import ROOT, capture, pin, read, receipts, require, sampler, shared, verify

PREFIX = retry.FRESH
SOURCE = ROOT/(PREFIX+"_a.json")
STUDY = ROOT/"mceg/studies/wasp18b/threshold_a3"
STOP = STUDY/"clip_stop.json"


def stopped():
    archive = {}
    root, checked = receipts.paired(PREFIX, "a_root", archive)
    path, prior = receipts.paired(PREFIX, "a", archive)
    require(SOURCE == path and pin(SOURCE)["sha256"] == "dc5da9eb912219379493a1b935192d7aedddd640391b533ae28505d6944ef47e",
            "Changed third A spectrum")
    state = read(path)
    receipt = shared.audit_spectrum(path)
    request = read(verify(state["request"]))
    first, p, t, _ = locate.check(path)
    require(checked["root_verified"] and root == verify(state["root"])
            and all(prior[k] == v for k, v in receipt.items()) and receipt["evidence_audit_passed"]
            and request["step"] == 3 and request["branch"] == receipt["branch"] == "a"
            and request["status"] == "pending" and request["settings"] == sampler.SETTINGS
            and state["model_fingerprint"]["sha256"] == sampler.MODEL
            and len(t) == len(p) == 450 and not receipt["physical_response_verified"]
            and state["diagnostics"]["splitting_clip_counts"] == [[45]*3] and state["replay_sigma"] == 0.,
            "Different stopping condition")
    with np.load(verify(state["measurements"])) as z:
        require(np.array_equal(z["parameters"][0], request["requested"]), "Wrong sampler position")
    try:
        sampler.qualified(path, state, prior)
    except ValueError as exc:
        require(str(exc) == "Unresolved clip", "Unrelated stop")
    else:
        raise ValueError("Unexpected acceptance")
    capture(archive, [*receipt["inputs"], *first["inputs"], *map(pin, [__file__, retry.__file__,
            locate.__file__, sampler.__file__, sampler.CHECK, receipts.__file__, shared.__file__,
            ROOT/(PREFIX+"_status.json"), ROOT/(PREFIX+"_plan.json")])])
    return dict(schema="exojax.p8-clip-stop/1", archive=archive, branch="a", position=3,
        parameters=request["requested"], model_sha256=sampler.MODEL, source=pin(path),
        diagnostics=state["diagnostics"], comparisons=receipt["comparisons"], restored=state["contexts_restored"],
        physical_response_verified=False, numerical_exclusion=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = stopped()
    if args.output:
        with args.output.open("x") as out:
            print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=out)
    print(result["diagnostics"], len(result["archive"]))
