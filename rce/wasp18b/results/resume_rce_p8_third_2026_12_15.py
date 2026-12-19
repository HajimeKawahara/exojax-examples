"""Replay one fixed integration with separate, request-specific transfer audits."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import review_rce_p8_third_threshold_2026_12_15 as third
from check_rce_p8_third_stop_2026_12_15 import (
    ROOT, SOURCE, STOP, capture, pin, read, require, retry, sampler, verify,
)


def qualified(path, item, audit):
    if path.resolve() != SOURCE:
        return sampler.qualified(path, item, audit)
    require(item == read(SOURCE) and item["branch"] == "a"
            and audit == read(SOURCE.with_name(SOURCE.stem+"_audit.json"))
            and not audit["physical_response_verified"] and audit["evidence_audit_passed"]
            and all(x["passed"] for c in audit["comparisons"] for x in c["checks"]),
            "Changed third response")
    proof = read(third.PROOF)
    require(proof["source"] == pin(SOURCE) and proof["branch"] == "a" and proof["position"] == 3
            and proof["model_sha256"] == sampler.MODEL and not proof["original_verified"]
            and proof["diagnostics"] == item["diagnostics"] and proof["local_clip_check"]
            and not proof["changed_detector_derivatives"]
            and proof["comparison"]["maximum_jump_in_spacing"] < .5
            and proof["comparison"]["all_sides_resolved"] and proof["comparison"]["controls"] > 0
            and [proof["exact_counts"]] == item["diagnostics"]["splitting_clip_counts"]
            and third.review() == proof, "Unverified third transfer")
    return list(map(pin, [__file__, third.__file__, third.PROOF, STOP]))


def replay(branch, paths):
    if branch != "a" or len(paths) < 3:
        return sampler.replay(branch, paths)
    require(len(paths) == 3 and paths[2].resolve() == SOURCE, "Unexpected request")
    previous = sampler.replay(branch, paths[:2])
    item = read(SOURCE)
    review = SOURCE.with_name(SOURCE.stem+"_audit.json")
    require(previous["status"] == "pending" and previous["step"] == 3
            and previous == read(verify(item["request"])), "Different third A prefix")
    extra = qualified(SOURCE, item, read(review))
    archive = read(sampler.ARCHIVE)
    initial = sampler.replay(branch, [])
    theta = np.array(initial["initial_parameters"])
    with np.load(verify(initial["inputs"][-3])) as z:
        truth, sigma = z["prediction"][0], z["sigma"]
        bank = [(theta, truth, z["spectral_jacobian"])]
    for path in paths:
        result = read(path)
        with np.load(verify(result["measurements"])) as z:
            require(np.array_equal(z["parameters"][0], read(verify(result["request"]))["requested"])
                    and np.array_equal(z["sigma"], sigma), "Different measured state")
            bank.append((z["parameters"][0], z["prediction"][0], z["spectral_jacobian"]))
    calls = 0

    def provider(p):
        nonlocal calls
        require(calls < len(bank), "Additional request")
        expected, f, j = bank[calls]
        tolerance = 4*np.finfo(float).eps if calls == 0 else 0.
        require(np.max(abs(p-expected)) <= tolerance, "Different position")
        calls += 1
        return f, j

    tree = sampler.physical_nuts.trajectory(provider, truth, sigma, np.array(archive["prior_lower"]),
                                            np.array(archive["prior_upper"]), theta, **sampler.SETTINGS)
    require(calls == len(bank) and tree["status"] == "complete"
            and tree["visited"] == [*previous["visited"], previous["requested"]], "Incomplete tree")
    inputs = [*previous["inputs"], item["request"], pin(SOURCE), pin(review), item["measurements"], *extra]
    static = {k: v for k, v in initial.items() if k not in ("status", "visited", "requested", "events", "inputs", "step")}
    return dict(tree, **static, step=calls, inputs=inputs)


def review():
    # All fresh requests stop at the original guard. Only these two specific
    # transfer receipts can qualify the two archived stops for replay.
    require(third.stop.stopped() == read(STOP), "Changed threshold stop")
    original = retry.audit.sampler
    pair = SimpleNamespace(**dict(vars(original), qualified=qualified, replay=replay))
    with patch.object(retry.audit, "sampler", pair):
        result = retry.review()
    require(retry.audit.sampler is original and all(
        [r["derivative_receipt"] for r in result["branches"][key]["measurements"]] == expected
        for key, expected in (("a", ["original", "original", "clip_transfer"]),
                              ("b", ["clip_transfer", "original", "original"]))),
        "Changed transfer tests")
    capture(result["archive"], map(pin, [__file__, third.PROOF, sampler.CHECK]))
    for path in (third.PROOF, sampler.CHECK):
        capture(result["archive"], [dict(path=str(ROOT/k), sha256=v) for k, v in read(path)["archive"].items()])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", choices=("a", "b"))
    parser.add_argument("--results", type=Path, nargs="*")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, choices=[3])
    args = parser.parse_args()
    require(bool(args.branch) == bool(args.results) and bool(args.branch) != bool(args.steps), "Choose one task")
    result = replay(args.branch, args.results) if args.branch else review()
    with args.output.open("x") as out:
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=out)
    print(result.get("status"), result.get("integrated"), result.get("step"))
