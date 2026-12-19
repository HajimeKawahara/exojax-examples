"""Resume a bounded prior/spectrum check without repeating completed spectra.

Replay only completed, validated evaluations with identical parameters, derivative
requests, source hashes, and the accepted physical model. New evaluations still
use the deterministic seed bank. The input report is never modified.
"""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np

import check_rce_wasp18b_p8_preflight as driver
from _rce_wasp18b_p8_check import execute
from diagnose_rce_wasp18b_p8_fallback import verify_historical_inputs
from diagnose_rce_wasp18b_p8_initialization import pin, read, require


def replaying_model(base, saved, source):
    def reusable(row):
        state = row.get("state", {})
        if not state.get("converged") or state.get("status") != 0:
            return False
        prediction = np.asarray(row.get("prediction", []))
        if prediction.shape != (121,) or not np.all(np.isfinite(prediction)):
            return False
        if row["derivatives"]:
            jacobian = np.asarray(row.get("spectral_jacobian", []))
            if jacobian.shape != (121, 3) or not np.all(np.isfinite(jacobian)):
                return False
        if row.get("status") == "valid":
            return True
        # The pinned model writes prediction only after all spectral checks.
        # Its final checkpoint can hit the time budget before the outer caller
        # adds status='valid'. Recover that completed output, not partial stages.
        return (saved.get("status") == "time_budget" and "status" not in row
                and state.get("domain_valid") and state.get("physics_valid"))

    completed = {(tuple(row["parameters"]), row["derivatives"]): row
                 for row in saved["evaluations"] if reusable(row)}

    class ResumedModel(base):
        def predict(self, parameters, record, save, *, derivatives=False):
            previous = completed.get((tuple(parameters), derivatives))
            if previous is None:
                return super().predict(parameters, record, save, derivatives=derivatives)
            record.update(deepcopy(previous), replayed_from=source)
            save()
            return np.asarray(previous["prediction"]), (
                np.asarray(previous["spectral_jacobian"]) if derivatives else None)

    return ResumedModel


def run(args, report, save):
    saved = read(args.input)
    require(saved["schema_version"] in ("exojax.p8-preflight/1", "exojax.p8-preflight-resume/1")
            and saved["status"] in ("complete", "time_budget", "failed"), "Expected a stopped preflight report")
    require(saved["mode"] in ("prior", "spectrum"), "This entry point resumes prior/spectrum checks only")
    verify_historical_inputs(saved["inputs"])
    # Preserve transitive source pins across more than one resumption.
    known = {entry["path"] for entry in report["inputs"]}
    report["inputs"].extend(deepcopy(entry) for entry in saved["inputs"] if entry["path"] not in known)
    args.mode, args.seed = saved["mode"], saved["random_seed"]
    args.count = len(saved["draws"]) if args.mode == "prior" else 4
    args.noise, args.max_evaluations = "observed", 20
    original = driver.PreparedPreflightModel
    report["resumed_from"] = pin(args.input)
    driver.PreparedPreflightModel = replaying_model(original, saved, report["resumed_from"])
    try:
        driver.run(args, report, save)
    finally:
        driver.PreparedPreflightModel = original


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, default=1500)
    args = parser.parse_args()
    require(args.max_seconds >= 0, "Invalid wall-time budget")
    execute(args, "exojax.p8-preflight-resume/1", run,
            [__file__, args.input, driver.__file__])
