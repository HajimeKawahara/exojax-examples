"""Recheck both finite energy experiments and export a portable evidence map."""

import argparse
import json
from pathlib import Path

import diagnose_rce_p8_limiter_2026_12_15 as refine
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify


def paired(prefix, stage, archive):
    for suffix in ("", "_audit"):
        base = prefix + "_" + stage + suffix
        path = ROOT / (base + ".json")
        task = ROOT / (base + "_task.json")
        receipt = ROOT / (base + "_task.json.done.json")
        done = read(receipt)
        require(done["status"] == "complete" and done["child_exit_code"] == 0
                and done["task"] == pin(task) and done["result"] == pin(path)
                and read(task)["plan"] == pin(ROOT / (prefix + "_plan.json")), "Unpaired task")
        for file in (task, receipt, path):
            archive[str(file.relative_to(ROOT))] = pin(file)["sha256"]
    return ROOT / (prefix + "_" + stage + ".json"), read(path)


def review():
    energy = refine.energy
    model = read(energy.checked.ARCHIVE)["model_sha256"]
    path = Path(__file__).resolve()
    archive = {str(path.relative_to(ROOT)): pin(path)["sha256"]}
    results = {}
    for name, replay in (("thermal", energy.audit), ("limiter", refine.audit)):
        prefix = "results/rce_p8_" + name + "_2026_12_15"
        status = read(ROOT / (prefix + "_status.json"))
        plan = read(verify(status["plan"]))
        require(status["status"] == "complete" and not status["hmc_ready"]
                and status["completed_stages"] == ["b", "b_audit", "a", "a_audit"],
                "Unfinished energy sequence")
        for p in [pin(ROOT / (prefix + "_status.json")), status["plan"], *plan["inputs"]]:
            archive[str(verify(p).relative_to(ROOT))] = p["sha256"]
        for b in "ba":
            path, receipt = paired(prefix, b, archive)
            data = read(path)
            actual = replay(path)
            require(actual["evidence_audit_passed"] and all(receipt[k] == v for k, v in actual.items())
                    and data["model_fingerprint"]["sha256"] == model and data["anchor_replay_error"] < .001,
                    "Changed evidence")
            for p in actual["inputs"]:
                archive[str(verify(p).relative_to(ROOT))] = p["sha256"]
            dest = results.setdefault(b, dict(linear=actual["linear"], anchor=data["source_profile"]["sha256"]))
            require(dest["linear"] == actual["linear"] and dest["anchor"] == data["source_profile"]["sha256"],
                    "Unpaired thermal matrices")
            rows = actual["comparisons"]
            perturbations = [s for r in rows for s in r["signs"]]
            passed = all(s["normalized_decay"] < 0 and s["centered_decay"] < 0 for s in perturbations)
            feasible = all(s["entropy_error"] < 1.e-7 and s["active_excess"] <= 1.e-8
                and s["inactive_excess"] < -1.e-8 and s["minimum_convection_cgs"] > .1
                and s["free_face_error_cgs"] < .001 and s["bottom_error_cgs"] <= .001 for s in perturbations)
            dest[name] = dict(elapsed_s=data["elapsed_seconds"], measurements=len(perturbations),
                decay=passed, feasible=feasible, all_comparisons=actual["nonlinear_probes_passed"],
                maximum_normalized_decay=max(s["normalized_decay"] for s in perturbations),
                maximum_centered_decay=max(s["centered_decay"] for s in perturbations),
                minimum_convective_flux_cgs=min(s["minimum_convection_cgs"] for s in perturbations),
                flux_comparisons=[{k: r[k] for k in ("mode", "step_K", "relative_flux_error", "passed")}
                                  for r in rows])
            if name == "limiter":
                dest[name].update(first_change=actual["limiter"], local_verified=actual["local_verified"],
                                  signed_probes=actual["measurements"], original_mixed=actual["earlier"])
    decay = all(r["linear"]["slowest_rate_per_s"] < 0 and all(r[k]["feasible"] and r[k]["decay"]
        for k in ("thermal", "limiter")) for r in results.values())
    local = all(all(t["passed"] for t in r["thermal"]["flux_comparisons"] if t["mode"] != "mixed")
                and r["limiter"]["local_verified"] for r in results.values())
    return dict(schema="exojax.p8-local-energy/1", model_sha256=model, archive=archive, branches=results,
        feasible_decay=decay, local_derivatives=local,
        original_comparisons=all(r["thermal"]["all_comparisons"] for r in results.values()),
        perturbations=sum(r[m]["measurements"] for r in results.values() for m in ("thermal", "limiter")),
        scope="Instantaneous convection. Initial entropy rates and finite local differences at two equilibria.",
        hmc_ready=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = review()
    with args.output.open("x") as stream:
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=stream)
    print({k: v for k, v in result.items() if k not in ("archive", "branches")})
