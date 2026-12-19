"""Continue the same B tree only with a separately checked threshold measurement.

Keep the failed automatic flag and the independent transfer check as two
receipts. Only the specific source in the second receipt can use this path.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import audit_rce_p8_clip_2026_12_15 as clip
import review_rce_p8_clip_classes_2026_12_15 as constants
import replay_rce_p8_nuts_2026_12_15 as original
from replay_rce_p8_nuts_2026_12_15 import ARCHIVE, MODEL, ROOT, SETTINGS, physical_nuts, pin, read, require, verify

CHECK = clip.STUDY/"clip_transfer.json"


def qualified(path, item, audit):
    require(item["status"] == "complete" and item["model_fingerprint"]["sha256"] == MODEL
            and pin(path) in audit["inputs"] and audit["evidence_audit_passed"]
            and audit["branch"] == item["branch"] and audit["comparisons"] == item["comparisons"]
            and all(c["passed"] for row in audit["comparisons"] for c in row["checks"]),
            "Unpaired spectral response")
    if audit["physical_response_verified"]:
        require(not np.any(item["diagnostics"]["splitting_clip_counts"]), "Unexpected active flag")
        return []
    proof = read(CHECK)
    require(not proof["original_verified"] and proof["local_clip_check"] and proof["model_sha256"] == MODEL
            and proof["source"] == pin(path) and proof["diagnostics"] == item["diagnostics"]
            and not proof["changed_detector_derivatives"] and item["branch"] == "b"
            and read(verify(item["request"]))["step"] == 1, "Unresolved clip")
    for k, v in proof["archive"].items():
        verify(dict(path=str(ROOT/k), sha256=v))
    verified = [ROOT/k for k in proof["archive"] if k.endswith(".json")
                and k.startswith("results/rce_p8_clip_") and "comparison" in read(ROOT/k)]
    require(len(verified) == 1 and clip.review(verified[0]) == proof, "Different clip review")
    classes = CHECK.with_name("clip_classes.json")
    summary = read(classes)
    scan = verify(read(verified[0])["location"])
    require(constants.inspect(scan) == summary and len(proof["locations"]) == summary["remaining"],
            "Changed constant intervals")
    return [pin(__file__), pin(CHECK), pin(clip.__file__), pin(classes), pin(constants.__file__)]


def replay(branch, results):
    if branch != "b" or not results:
        return original.replay(branch, results)
    start = original.replay(branch, [])
    study = read(ARCHIVE)
    with np.load(verify(start["inputs"][-3])) as base:
        truth, sigma, jac = base["prediction"][0], base["sigma"], base["spectral_jacobian"]
    inputs = start["inputs"].copy()
    p0 = np.asarray(start["initial_parameters"])
    bank = [(p0, truth, jac)]
    for index, path in enumerate(results, 1):
        item = read(path)
        other = path.with_name(path.stem+"_audit.json")
        extra = qualified(path, item, read(other))
        req = read(verify(item["request"]))
        require(item["branch"] == req["branch"] == branch and req["step"] == index and
                req["settings"] == SETTINGS and req["inputs"] == inputs and req["status"] == "pending"
                and (index > 1 or req == start) and (index == 1) == bool(extra),
                "Changed sampler prefix")
        with np.load(verify(item["measurements"])) as z:
            require(np.array_equal(z["parameters"][0], req["requested"])
                    and np.array_equal(sigma, z["sigma"]), "Unpaired response")
            bank.append((z["parameters"][0], z["prediction"][0], z["spectral_jacobian"]))
        inputs.extend([item["request"], pin(path), pin(other), item["measurements"], *extra])
    calls = 0

    def provider(p):
        nonlocal calls
        if calls == len(bank):
            raise physical_nuts.NeedEvaluation(p)
        expected, f, j = bank[calls]
        tol = 4*np.finfo(float).eps if calls == 0 else 0.
        require(np.max(abs(p-expected)) <= tol, "Different physical request")
        calls += 1
        return f, j

    tree = physical_nuts.trajectory(provider, truth, sigma, np.asarray(study["prior_lower"]),
                                   np.asarray(study["prior_upper"]), p0, **SETTINGS)
    require(calls == len(bank), "Unused physical response")
    static = {k:v for k, v in start.items() if k not in ("status", "visited", "requested", "events", "inputs", "step")}
    return dict(tree, **static, step=calls, inputs=inputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--branch", choices=("a", "b"), required=True)
    parser.add_argument("--results", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    result = replay(args.branch, args.results)
    with args.output.open("x") as out:
        print(json.dumps(result, indent=2, allow_nan=False), file=out)
    print(result["status"], result.get("requested", result["events"][-1]))
