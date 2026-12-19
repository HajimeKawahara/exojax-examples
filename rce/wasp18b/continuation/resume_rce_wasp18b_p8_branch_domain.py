"""Resume bounded branch probes using only complete, identical evaluations."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np

import check_rce_wasp18b_p8_branch_domain as base
from _rce_wasp18b_p8_check import execute
from diagnose_rce_wasp18b_p8_fallback import verify_historical_inputs
from diagnose_rce_wasp18b_p8_initialization import ROOT, pin, read, require


def replaying_model(model, source, evidence):
    """Keep completed failures as failures and rerun the call-order controls."""
    cached = {}
    for point in source["runs"]:
        for branch in point["branches"]:
            for row in branch["evaluations"]:
                steps = row.get("path", [])
                complete = bool(steps and "strict_root" in steps[-1] and "seconds" in row)
                reached = row.get("target_reached", False)
                if reached:
                    complete &= (len(steps) == row["segments"] and row["state"] == steps[-1]["state"]
                                 and all(s["strict_root"] and s["anchor_guard_passed"] for s in steps))
                else:
                    complete &= (row.get("stop_reason") in ("native_or_audit_failure", "local_tracking_guard")
                                 and not (steps[-1].get("strict_root") and steps[-1].get("anchor_guard_passed")))
                if complete:
                    key = (row["branch"], tuple(row["parameters"]), row["segments"])
                    require(key not in cached, "Duplicate complete evaluation in replay source")
                    cached[key] = row

    class ReplayedModel(model):
        def solve(self, parameters, record, save, *, segments=2):
            key = (self.branch, tuple(np.asarray(parameters)), segments)
            # Repeated targets are fresh physical solves, not cache checks.
            if "target_index" in record or key not in cached:
                return super().solve(parameters, record, save, segments=segments)
            row = deepcopy(cached[key])
            row.update(replayed_from=evidence, source_seconds=row["seconds"], seconds=0.)
            record.update(row)
            save()
            if not row["target_reached"]:
                raise FloatingPointError(row["stop_reason"] + "; replayed complete failure")
            import jax.numpy as jnp
            from exojax.atm.rce_device import DeviceRceResult
            return DeviceRceResult(**{key: jnp.asarray(value) for key, value in row["state"].items()})

    return ReplayedModel


def run(args, report, save):
    source = read(args.input)
    require(source["schema_version"] == "exojax.p8-branch-domain/1"
            and source["status"] in ("complete", "time_budget"), "Require a closed branch survey")
    verify_historical_inputs(source["inputs"])
    require(source["execution_adapter"]["restored"] and source["diffgrid_compatibility"]["restored"],
            "Unrestored source adapter")
    require(source["directions"] == base.DIRECTIONS.tolist() and source["path_segments"] == [1, 2],
            "Changed probe design")
    args.radius = source["radius_over_prior_width"]
    report["inputs"].extend(source["inputs"])
    report["evaluation_replay"] = dict(source=pin(args.input), restored=False,
        scope="Exact branch, parameters, segments, sources, and complete path only; repeats rerun.")
    import sys
    sys.path.insert(0, str(ROOT / "examples"))
    import _rce_wasp18b_p8_branch_model as module
    original = module.PreparedBranchModel
    module.PreparedBranchModel = replaying_model(original, source, pin(args.input))
    try:
        base.run(args, report, save)
    finally:
        module.PreparedBranchModel = original
        report["evaluation_replay"]["restored"] = True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, default=1500)
    args = parser.parse_args()
    require(0 < args.max_seconds <= 1500, "Use a bounded continuation")
    execute(args, "exojax.p8-branch-domain/1", run, [__file__, args.input,
        ROOT / "continuation/check_rce_wasp18b_p8_branch_domain.py", base.SOURCE,
        ROOT / "continuation/_rce_wasp18b_p8_branch_model.py"])
