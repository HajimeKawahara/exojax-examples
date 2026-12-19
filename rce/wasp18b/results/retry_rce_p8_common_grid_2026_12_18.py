"""Verify a stopped C354 measurement and its repeat alongside C418.

Only the paths of the new requests, their controls and the service name
may differ. A partial correction has no usable spectrum or derivative.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import analyze_rce_p8_common_grid_2026_12_15 as response
from analyze_rce_p8_common_grid_2026_12_15 import ROOT, grid, pin, read, receipts, require, shared, verify


def base(n, attempt=0):
    return f"results/rce_p8_common_{n}_2026_12_15_shared" + "_retry"*attempt


def retain(archive, item):
    path = verify(item)
    key = str(path.relative_to(ROOT))
    require(archive.setdefault(key, item["sha256"]) == item["sha256"], "Conflicting inputs")
    return path


def interruption(archive, attempt):
    old = base(354, attempt)
    files = [ROOT/(old + suffix) for suffix in ("_status.json", "_b_root.json", "_b_root_task.json")]
    files.extend(Path(str(files[2]) + suffix) for suffix in (".status.json", ".memory.jsonl", ".log", ".resources.txt"))
    status, root, task, stop = map(read, files[:4])
    plan = read(retain(archive, status["plan"]))
    require(status["status"] == stop["status"] == "failed" and status["active_stage"] == "b_root"
            and not status["completed_stages"] and stop["task"] == pin(files[2])
            and task["plan"] == status["plan"] and plan["prefix"] == str(ROOT/old)
            and stop["service_unit"] == status["active_unit"] == task["service_unit"]
            and stop["error"] == "ValueError: Memory PSI reached 10 percent"
            and root["branch"] == "b" and root["layers"] == 354
            and root["request"] == plan["requests"]["b"] and not root["runs"] and "measurements" not in root
            and len(root["points"]) == 1 and root["points"][0]["index"] == 0
            and set(root["points"][0]) <= {"index", "parameters", "path"}, "Unexpected interruption")
    samples = list(map(json.loads, files[4].read_text().splitlines()))
    require(samples and all(r["service"]["path"].endswith("/"+stop["service_unit"]) for r in samples),
            "Missing resource record")
    peaks = {}
    for key in ("service", "parent"):
        peaks[key] = max(r[key]["pressure"]["some_avg10"] for r in samples)
        require(all(r[key]["events"][k] == samples[0][key]["events"][k]
                    for r in samples for k in ("oom", "oom_kill")), "Out of memory event")
    require(max(peaks.values()) >= plan["pressure_stop_percent"] == 10., "Missing pressure stop")
    for item in [*plan["inputs"], *map(pin, files)]:
        retain(archive, item)
    fresh = read(retain(archive, pin(ROOT/(base(354, attempt+1)+"_plan.json"))))
    replacement = {plan["control"]["path"]: fresh["control"]}
    for k in "ba":
        a, b = (p["requests"][k] for p in (plan, fresh))
        require(a["sha256"] == b["sha256"] and read(verify(a)) == read(verify(b)), "Changed request")
        replacement[a["path"]] = b

    def update(items):
        return [replacement.get(row["path"], row) for row in items]

    before, after = (read(verify(p["control"])) for p in (plan, fresh))
    require(before["controls_passed"] and after == dict(before, inputs=update(before["inputs"]))
            and fresh == dict(plan, prefix=plan["prefix"]+"_retry", inputs=update(plan["inputs"]),
                              service_unit=plan["service_unit"].replace(".service", "-retry.service"),
                              requests=fresh["requests"], control=fresh["control"]), "Changed controls or limits")
    return dict(prefix=old, stage=root["stage"], elapsed_s=stop["elapsed_seconds"], peak_percent=peaks,
                unfinished_iterations=len(root["points"][0].get("path", [])), measured_points=0)


def review(attempt):
    """Extend the unmodified C418 review with the independently measured C354 repeat."""
    checked = response.review([418])
    archive, measures = checked["archive"], checked["measured"]
    retain(archive, pin(__file__))
    stops = [interruption(archive, i) for i in range(attempt)]
    prefix = base(354, attempt)
    status = read(retain(archive, pin(ROOT/(prefix+"_status.json"))))
    plan = read(retain(archive, status["plan"]))
    require(status["status"] == "complete" and plan["prefix"] == str(ROOT/prefix)
            and plan["drivers"]["review"] == pin(shared.__file__)
            and status["completed_stages"] == [s for b in "ba" for s in
                (b+"_root", b+"_root_audit", b, b+"_audit")], "Incomplete repeat")
    for item in plan["inputs"]:
        retain(archive, item)
    checks = read(verify(plan["control"]))
    requests = [verify(plan["requests"][b]) for b in "ba"]
    require(checks["controls_passed"] and all(checks[k] == v for k, v in shared.controls(requests, None).items()),
            "Changed pressure controls")
    study = read(grid.checked.ARCHIVE)
    args = [np.array(study[k]) for k in ("parameters", "prior_lower", "prior_upper")]
    coarse, refinements = {}, []
    for b in "ab":
        for stage, audit in ((b+"_root", shared.audit_root), (b, shared.audit_spectrum)):
            path, proof = receipts.paired(prefix, stage, archive)
            actual, record = audit(path), read(path)
            require(actual["evidence_audit_passed"] and actual["branch"] == b and actual["layers"] == 354
                    and all(proof[k] == v for k, v in actual.items()), "Failed pressure replay")
            for item in actual["inputs"]:
                retain(archive, item)
            if stage.endswith("_root"):
                retain(archive, record["independent_measurements"])
                retain(archive, record["physical_batch_controls"]["measurements"])
                center = pin(path)
                require(record["request"] == plan["requests"][b], "Changed request")
                if b == "b":
                    for stop in stops:
                        partial = read(ROOT/(stop["prefix"]+"_b_root.json"))["points"][0].get("path", [])
                        require(record["points"][0]["path"][:len(partial)] == partial, "Changed correction history")
                        stop["prefix_reproduced"] = True
                root = dict(actual["comparison"], direct=actual["direct_checks"], shared_flux=actual["shared_flux_checks"])
            else:
                require(record["root"] == center and actual["physical_response_verified"], "Unverified derivative")
                measures[b+"354"] = dict(checked=True, root=root, measurements=actual["comparisons"],
                                         replay_sigma=record["replay_sigma"])
        states = []
        for n, tag in ((354, prefix), (418, base(418))):
            key = tag+"_"+b+".npz"
            source = pin(ROOT/key)
            require(archive[key] == source["sha256"], "Unreviewed response")
            states.append(response.measure(source, b, n, grid.anchor(b, n).saved, args[0]))
        coarse[b] = states[0]
        checked["scores"][b+"354"] = states[0]["g"].tolist()
        np.testing.assert_allclose(states[1]["g"], checked["scores"][b+"418"], rtol=1.e-12)
        refinements.append(response.compare(*states, *args))
    fine_a, fine_b, shared_grid = checked["comparisons"]
    checked["comparisons"] = [refinements[0], fine_a, refinements[1], fine_b,
                              response.compare(coarse["a"], coarse["b"], *args), shared_grid]
    require(checked["all_local_checks"] and len(measures) == 4 and len(checked["comparisons"]) == 6,
            "Incomplete grid comparison")
    return dict(checked, shared_grids=[354, 418], interruptions=stops)


def identify(n, attempt):
    """Apply the original two likelihoods to the verified responses on the same grid."""
    import check_rce_p8_identification_2026_12_15 as contrast

    record = contrast.STUDY/"response.json"
    checked = read(record)
    require(checked == json.loads(json.dumps(review(attempt), allow_nan=False)) and contrast.jax.config.x64_enabled,
            "Changed response or precision")
    control = contrast.STUDY/"fixed_noise.json"
    require(pin(control)["sha256"] == "d06f3184233956990386c38cbdbb26ad9b453099baff2e4b55a6f631af934d13",
            "Changed covariance")
    recipe = read(control)
    archive = checked["archive"].copy()
    for key, digest in recipe["archive"].items():
        retain(archive, dict(path=str(ROOT/key), sha256=digest))
    for path in (record, control, contrast.__file__, contrast.noise.__file__, contrast.correlated.__file__,
                 contrast.likelihood.__file__, contrast.marginal.__file__):
        retain(archive, pin(path))
    require(n in checked["shared_grids"], "Unknown pressure grid")
    prefix = base(n, attempt if n == 354 else 0)
    spectra, gradients = [], []
    for b in "ab":
        key = prefix+"_"+b+".npz"
        with np.load(verify(dict(path=str(ROOT/key), sha256=archive[key])), allow_pickle=False) as z:
            identity = [z["observed"], z["sigma"], z["parameters"][0]]
            if spectra:
                require(all(np.array_equal(a, b) for a, b in zip((y, s, p), identity)), "Changed input")
            y, s, p = identity
            require(z["temperature_K"].shape[1] == n+1, "Different grid")
            spectra.append(z["prediction"][0])
            gradients.append(z["spectral_jacobian"])
    total = contrast.TOTALITY
    require(recipe["sigma"] == s.tolist() and archive[str(total.relative_to(ROOT))] == pin(total)["sha256"],
            "Different errors or trials")
    with np.load(total, allow_pickle=False) as z:
        design = json.loads(str(z["design"]))
        trials = {k: z[str(k)][:, 122:]-design["spectrum"] for k in contrast.LENGTHS}
    c = contrast.noise.covariance(recipe["tests"]["totality"]["training"])
    cases = {name: contrast.compare(np.stack(spectra), np.stack(gradients), y, s, cov, trials)
             for name, cov in (("diagonal", np.eye(len(s))), ("fixed", c))}
    return dict(schema="exojax.p8-distinction/1", layers=n, solution_order=["a", "b"], parameters=p.tolist(),
                cases=cases, draws_per_duration=contrast.DRAWS, archive=archive, branch_prior_assigned=False,
                scope="Two solutions at one cold point. A translated warm residual is a stress test.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("stop", "review", "identify"))
    parser.add_argument("--layers", type=int, choices=(354, 418))
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    require(args.attempt > 0 and (args.mode == "identify") == (args.layers is not None), "Invalid comparison")
    if args.mode == "stop":
        print([interruption({}, i) for i in range(args.attempt)])
    else:
        report = review(args.attempt) if args.mode == "review" else identify(args.layers, args.attempt)
        if args.output:
            with args.output.open("x") as out:
                print(json.dumps(report, sort_keys=True, allow_nan=False, indent=2), file=out)
        print(report.get("all_local_checks", report.get("layers")), len(report["archive"]))
