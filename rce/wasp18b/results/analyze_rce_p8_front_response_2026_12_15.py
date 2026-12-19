"""Compare the displaced C482 front with the A and B reference spectra."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import analyze_rce_p8_common_grid_2026_12_15 as response
import measure_rce_p8_front_response_2026_12_15 as trial
import run_rce_p8_transition_2026_12_15 as controller
from measure_rce_p8_front_response_2026_12_15 import NAME, ROOT, checked, grid, pin, read, require, verify


TAG = "front_response_2026_12_15"
PREFIX = "results/rce_p8_"+TAG


def controls(request):
    with patch.multiple(grid, load=trial.load, FILES=trial.FILES):
        result = grid.controls([request])
    result["inputs"] = checked.setup.unique_inputs([*result["inputs"], *map(pin, (
        __file__, response.__file__, response.receipts.__file__, controller.__file__))])
    return result


def prepare():
    a = trial.anchor()
    prefix = ROOT/PREFIX
    request, control, plan = [controller.q.related(prefix, "_"+suffix+".json")
                              for suffix in (NAME+"_request", "controls", "plan")]
    require(not any(p.exists() for p in (request, control, plan)), "Existing front test")
    controller.q.runtime.write_new(request, trial.request(a))
    result = controls(request)
    controller.q.runtime.write_new(control, result)
    args = SimpleNamespace(controls=control, driver=Path(trial.__file__), branches=[NAME])
    unit = "exojax-rce-p8-"+TAG.replace("_", "-")+".service"
    controller.prepare(args, plan, unit, prefix)
    return result["cases"]


def review():
    archive = {}

    def register(item):
        path = verify(item)
        key = str(path.relative_to(ROOT))
        require(archive.setdefault(key, item["sha256"]) == item["sha256"], "Conflicting data")
        return path

    status = read(register(pin(ROOT/(PREFIX+"_status.json"))))
    plan = read(register(status["plan"]))
    request = register(plan["requests"][NAME])
    control = read(register(plan["control"]))
    require(status["status"] == "complete" and plan["drivers"]["review"] == pin(trial.__file__)
            and status["completed_stages"] == [NAME+"_root", NAME+"_root_audit", NAME, NAME+"_audit"]
            and all(control[k] == v for k, v in controls(request).items()), "Changed front plan")
    for item in plan["inputs"]:
        register(item)
    a = trial.load(request)
    with trial.detector():
        for stage, audit in ((NAME+"_root", trial.audit), (NAME, grid.audit_spectrum)):
            path, proof = response.receipts.paired(PREFIX, stage, archive)
            actual, data = audit(path), read(path)
            require(actual["evidence_audit_passed"] and all(proof[k] == v for k, v in actual.items()),
                    "Changed front measurements")
            for item in actual["inputs"]:
                register(item)
            if stage.endswith("_root"):
                root = pin(path)
                require(data["request"] == pin(request), "Wrong front")
                register(data["physical_batch_controls"]["measurements"])
                central = data["points"][0]
                shift = float(max(abs(a.t-central["temperature_K"])))
                require(shift < .05 and all(p["native_state"]["iterations"] == 0 and
                        p["native_state"]["converged"] for p in data["points"]), "Unverified front")
                checks = dict(actual["comparison"], thermal=data["thermal"], shift_K=shift,
                              parameter_checks=data["parameter_jvp_checks"], shared_flux=actual["shared_flux_checks"])
            else:
                require(data["root"] == root, "Different front for the observation")
                target = response.measure(data["measurements"], NAME, a.layers, a.saved, a.p)
    study = read(checked.ARCHIVE)
    bounds = [np.array(study[k]) for k in ("prior_lower", "prior_upper")]
    comparisons = {}
    for branch, layers in (("a", 450), ("b", 482)):
        original = checked.anchor(branch)
        register(original.descriptor["source"])
        item = pin(trial.BASE.with_name(trial.BASE.name.replace("_b_spectrum", "_"+branch+"_spectrum")))
        require(study["archive"][str(register(item).relative_to(ROOT))] == item["sha256"]
                and original.saved["model_fingerprint"] == a.saved["model_fingerprint"],
                "Changed pressure reference")
        point = response.measure(item, branch, layers, original.saved, a.p)
        record = next(s for s in study["gradients"] if s["branch"] == branch)
        np.testing.assert_allclose(point["g"], record["log_likelihood_gradient"], rtol=1.e-10)
        comparisons[branch] = response.compare(point, target, a.p, *bounds)
    return dict(schema="exojax.p8-front-response-study/1", archive=archive, front=170, layers=a.layers,
        scope="Response of a distinct C482 front at the original physical parameters.",
        saved_state_replay_sigma=data["replay_sigma"], parameters=a.p.tolist(), checks=checks,
        spectral_checks=actual["comparisons"], candidate_score=target["g"].tolist(), comparisons=comparisons,
        derivative_verified=actual["physical_response_verified"], model=study["model_sha256"],
        original_A_verified=False, branch_prior_assigned=False, hmc_ready=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.prepare:
        print(prepare())
    else:
        result = review()
        with args.output.open("x") as output:
            print(json.dumps(result, indent=2, allow_nan=False, sort_keys=True), file=output)
        print(result["derivative_verified"], result["comparisons"])
