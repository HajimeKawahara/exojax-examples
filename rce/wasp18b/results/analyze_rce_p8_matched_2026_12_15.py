"""Plan and check the candidate comparison using the native P7 pressure grid."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import analyze_rce_p8_energy_2026_12_15 as receipts
import measure_rce_p8_matched_2026_12_15 as trial
import run_rce_p8_transition_2026_12_15 as controller
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify


TAG = "matched_2026_12_15"
PREFIX = "results/rce_p8_"+TAG


def prepare():
    a = trial.anchor()
    prefix = ROOT / PREFIX
    files = {s: controller.q.related(prefix, "_"+s+".json") for s in ("p7_request", "controls", "plan")}
    require(not any(p.exists() for p in files.values()), "Existing matched-grid plan")
    controller.q.runtime.write_new(files["p7_request"], trial.request(a))
    control = trial.controls(a, files["p7_request"])
    control["inputs"] = trial.checked.setup.unique_inputs([*control["inputs"], pin(__file__)])
    controller.q.runtime.write_new(files["controls"], control)
    args = SimpleNamespace(controls=files["controls"], driver=Path(trial.__file__), branches=["p7"])
    controller.prepare(args, files["plan"], "exojax-rce-p8-"+TAG.replace("_", "-")+".service", prefix)
    return dict(prepared=True, tag=TAG, normalized_error=control["normalized_response_error"])


def compare(a, t, dt, f, j):
    s, y = a.sigma, a.observed
    require(t.shape == a.t.shape and dt.shape == a.dt7.shape and f.shape == a.prediction.shape
            and j.shape == a.j7.shape and all(np.all(np.isfinite(x)) for x in (t, dt, f, j)),
            "Changed measured quantities")
    r, r7 = (y-f)/s, (y-a.prediction)/s
    delta = r7-r
    g = (j/s[:, None]).T@r
    g7 = (a.j7/s[:, None]).T@r7
    change = np.linalg.norm((j-a.j7)/s[:, None], axis=0)/np.maximum(1., np.linalg.norm(a.j7/s[:, None], axis=0))
    q = trial.checked.common.SPECTRAL_BUDGET
    return dict(peak_temperature_K=float(np.max(abs(t-a.t))), rms_temperature_K=float(np.sqrt(np.mean((t-a.t)**2))),
        maximum_bin_sigma=float(max(abs(delta))), norm_sigma=float(np.linalg.norm(delta)), relative_J=change.tolist(),
        maximum_temperature_response_K=np.max(abs(dt-a.dt7), axis=0).tolist(),
        p7_chi_square=float(r7@r7), corrected_chi_square=float(r@r), conditional_log_ratio=float(.5*(r7@r7-r@r)),
        p7_score=g7.tolist(), corrected_score=g.tolist(), budget=q,
        within_spectral_budget=bool(max(abs(delta)) < q["max_sigma_less_than"]
                                   and np.linalg.norm(delta) < q["weighted_norm_less_than"]))


def review():
    archive = {}

    def register(item):
        source = verify(item)
        key = str(source.relative_to(ROOT))
        require(archive.setdefault(key, item["sha256"]) == item["sha256"], "Changed measurement")
        return source

    status = read(register(pin(ROOT / (PREFIX + "_status.json"))))
    plan = read(register(status["plan"]))
    require(status["status"] == "complete" and plan["drivers"]["review"] == pin(trial.__file__)
            and status["completed_stages"] == ["p7_root", "p7_root_audit", "p7", "p7_audit"],
            "Unfinished matched-grid check")
    for item in [*plan["inputs"], pin(__file__), pin(receipts.__file__)]:
        register(item)
    a = trial.anchor()
    with trial.configured():
        for stage, audit in (("p7_root", trial.audit), ("p7", trial.grid.audit_spectrum)):
            path, proof = receipts.paired(PREFIX, stage, archive)
            actual, data = audit(path), read(path)
            require(actual["evidence_audit_passed"] and all(proof[k] == v for k, v in actual.items()),
                    "Changed measurement audit")
            for item in actual["inputs"]:
                register(item)
            if stage == "p7_root":
                root, result = pin(path), actual["comparison"]
                fixed = data["fixed_temperature"]
                moved = data["changed_interfaces"]
                for item in (data["independent_measurements"], data["physical_batch_controls"]["measurements"]):
                    register(item)
            else:
                require(data["root"] == root, "Different matched root")
                with np.load(register(data["measurements"])) as z:
                    measured = compare(a, z["temperature_K"][0], z["temperature_response"],
                                       z["prediction"][0], z["spectral_jacobian"])
    return dict(schema="exojax.p8-matched/1", archive=archive, parameters=a.p.tolist(), layers=32,
                scope="Change of broadband radiation model at fixed P7 pressure faces and candidate inputs.",
                model=a.saved["model_fingerprint"]["sha256"], fixed_temperature_flux_residual_cgs=fixed[:33],
                changed_interfaces=moved, root_checks=result, resolved_checks=actual["comparisons"],
                derivative_verified=actual["physical_response_verified"], replay_sigma=data["replay_sigma"],
                pressure_convergence_verified=False, **measured)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = prepare() if args.prepare else review()
    if args.output:
        with args.output.open("x") as stream:
            print(json.dumps(results, sort_keys=True, indent=2, allow_nan=False), file=stream)
    print({k: v for k, v in results.items() if not isinstance(v, (dict, list))})
