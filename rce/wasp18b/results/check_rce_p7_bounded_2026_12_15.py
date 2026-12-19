"""Use a single temperature initialization and Newton policy on every request.

The grid supplies initial temperatures only. Every value and derivative
used by the sampler needs its own equilibrium and spectrum.
"""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import analyze_rce_p7_candidate_2026_12_15 as candidate
import check_rce_p7_adjacent_masks_2026_12_15 as masks
import check_rce_p7_fixed_2026_12_15 as fixed
from check_rce_p7_adjacent_masks_2026_12_15 import (
    ROOT, STUDY, audit, current, fresh, grid, job, measure, pin, read, require,
)
from preflight_rce_wasp18b_p8_opacity_completion import verify

CONTROL = STUDY/"bounded.json"
SCOPE = "Three conditional P7 transitions with a fixed proposal and trilinear initial temperatures."
READ = fixed.carry.read_rows
ROOT_CHECK = audit.audit.recovery.root


def reference(path, report, files):
    key = str(path.relative_to(ROOT))
    report_pin = pin(report)
    data = read(verify(report_pin))
    require(data["archive"][key] == pin(path)["sha256"], "Unverified comparison")
    files.extend([report_pin, pin(path)])
    return READ(path)


def prepare(before=False):
    predict, seed, files, meta, cases = grid.setup(before)
    files.extend(map(pin, (__file__, fresh.__file__, masks.__file__, candidate.__file__, fixed.__file__)))
    verified = {}
    for path, report in ((masks.ORIGINAL, masks.PROOF), (masks.ATTEMPT, masks.CHECK),
                         (ROOT/"results/rce_p7_adjacent_masks_2026_12_15.jsonl", STUDY/"mask_trials.json")):
        for row in reference(path, report, files):
            if row["event"] == "root":
                p = tuple(row["parameters"])
                require(p not in verified, "Ambiguous control")
                verified[p] = row
    require(len(cases) == 15 and set(verified) == {tuple(p) for _, _, p in cases}, "Missing control")
    return (predict, seed, files, meta, cases), verified


def verified_changes(row):
    """Reconstruct every changed guess and check the affine conditions independently."""
    active = np.zeros(32, bool)
    changes = []
    for i, r in enumerate(row["path"]):
        q, j = np.array(r["q"]), np.array(r["jacobian"])[:, :33]
        history = []
        dx, active = masks.choose(q, j, active, history)
        require(np.array_equal(r["mask"], active), "Changed interfaces")
        if history:
            v = q+j@dx
            require(max(abs(v[:33][np.r_[True, ~active]])) <= .1 and np.all(v[1:33][active] <= 0.)
                    and np.all(v[33:][~active] <= 0.) and np.all(abs(v[33:][active]) <= 1.e-8),
                    "Invalid affine solution")
            changes.append(dict(history[0], iteration=i))
    _, final = masks.ORIGINAL_STEP(np.array(row["verification"]["q"]), j, active)
    require(np.array_equal(active, final), "Unstable final active set")
    return changes


def probes(path, run):
    setup, earlier = prepare(run)
    with patch.object(measure, "setup", lambda: setup), patch.object(job.branch, "active_step", masks.choose), \
            patch.multiple(current, solve=fresh.solve, replay=fresh.replay):
        if run:
            return measure.measure(path)
        result = audit.analyze(path)
    for item, row in zip(result["tested"], READ(path)[1:-1], strict=True):
        if not item["failed"]:
            old = earlier[tuple(row["parameters"])]
            require(row["path"][0]["x"] == old["path"][0]["x"], "Changed first temperatures")
            item.update(comparison=candidate.comparison(row, old, exact=False), changes=verified_changes(row))
    result.update(schema="exojax.p7-bounded/1", scope="Same bounded Newton policy at all 15 P7 probes.",
                  all_matched=all(not t["failed"] and t["comparison"]["passed"] for t in result["tested"]))
    return result


def solve(*args):
    # Use the unmodified native certification inside the bounded correction.
    with patch.object(job, "solve", current.SOLVE):
        return fresh.solve(*args)


def root(row, p, seed, internal):
    x, mask = current.predict(seed, p)
    checked = ROOT_CHECK(row, p, (x, p, np.array(row["predictor_q"]),
                                  np.array(row["predictor_jacobian"]), mask), internal)
    return dict(checked, changes=verified_changes(row))


@contextmanager
def experiment(seconds=None):
    setup, _ = prepare()
    proof = read(CONTROL)
    require(proof["schema"] == "exojax.p7-bounded/1" and proof["roots"] == 15
            and proof["all_matched"] and proof["failures"] == 0, "Unmatched grid test")
    require(proof["archive"][str(Path(__file__).resolve().relative_to(ROOT))] == pin(__file__)["sha256"]
            and [t["point"] for t in proof["tested"]] == [p.tolist() for _, _, p in setup[-1]]
            and all(t["comparison"]["passed"] for t in proof["tested"]), "Changed numerical policy")
    meta, plan, files = fixed.experiment()
    files.extend([pin(CONTROL), *setup[2]])
    for key, value in proof["archive"].items():
        verify(dict(path=ROOT/key, sha256=value))
    with patch.object(fixed, "SCOPE", SCOPE), fixed.active(seconds), \
            patch.object(fixed.initial, "experiment", lambda: (meta, plan, files)), \
            patch.object(fixed.trial, "experiment", lambda: (meta, plan, files)), \
            patch.multiple(current, predict=setup[0], replay=fresh.replay), \
            patch.object(job.branch, "active_step", masks.choose), patch.object(job, "solve", solve), \
            patch.object(audit.audit.recovery, "root", root):
        yield plan


def compare(path):
    result = fixed.review(path)
    other = ROOT/"results/rce_p7_fixed_2026_12_15.jsonl"
    files = []
    baseline = reference(other, STUDY/"fixed.json", files)
    rows = READ(path)
    require(rows[0]["settings"] == baseline[0]["settings"], "Changed proposal or likelihood")
    for entry in files:
        result["archive"][str(verify(entry).relative_to(ROOT))] = entry["sha256"]
    checks = []
    for new, old in zip(rows[2:5], baseline[2:5], strict=True):
        require(new["event"] == old["event"] == "root" and new["parameters"] == old["parameters"],
                "Changed initial composition or forcing")
        checks.append(candidate.comparison(new, old, exact=False))
    require(all(t["passed"] for t in checks), "Different initial equilibria")
    result.update(schema="exojax.p7-bounded-paths/1", initial_checks=checks,
                  first_matrix="fresh at each Newton step", continuous_support_verified=False)
    return result


def main(args):
    if args.mode == "plan":
        return len(prepare()[1])
    if args.mode in ("probes", "verify"):
        return probes(args.path, args.mode == "probes")
    with experiment(args.seconds if args.mode == "run" else None):
        if args.mode == "run":
            return fixed.initial.run(args.path)
        if args.mode == "review":
            return compare(args.path)
        check = fixed.initial.analyze(args.path, partial=True)
        if args.mode == "resume":
            return fixed.carry.resume("pilot", args.path, args.output, args.seconds)
        return check


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "probes", "verify", "run", "resume", "check", "review"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seconds", type=int, default=20500)
    args = parser.parse_args()
    require(0 < args.seconds <= 22000 and (args.mode != "resume" or args.output), "Invalid restart")
    result = main(args)
    if args.mode in ("verify", "review") and args.output:
        with args.output.open("x") as stream:
            print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=stream)
    if isinstance(result, dict):
        print({k: v for k, v in result.items() if k in ("all_matched", "failures", "calls", "moving_draws",
                                                        "spectra", "full_turns", "initial_checks")})
    else:
        print(result)
