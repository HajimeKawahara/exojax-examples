"""Replay every attempted correction from the independent grid initialization."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import measure_rce_p7_grid_seed_2026_12_15 as measure
from measure_rce_p7_grid_seed_2026_12_15 import ROOT, current, job, pin, read, require, verify

audit = current.initial.audit
energy = audit.energy


def replay(point, row, initial, base, internal, model):
    if row["event"] == "failed":
        require(row["error"] in measure.FAILURES and row["attempts"], "Unexpected failure")
        measure.replay_failure(base, point, row)
        return dict(failed=True, error=row["error"], evaluations=len(row["attempts"]))
    x, mask = initial(base, point)
    require(not mask.any() and np.array_equal(x, row["path"][0]["x"]), "Unverified initial state")
    seed = (x, point, np.asarray(row["predictor_q"]), np.asarray(row["predictor_jacobian"]), mask)
    n = current.replay(base, row)
    state = audit.recovery.root(row, point, seed, internal)
    require(n == state["iterations"], "Missing physical corrections")
    return dict(state, failed=False, first_K=[float(v) for v in np.exp(x)],
                initial_error_K=float(max(abs(np.exp(x)-row["temperature"]))),
                energy=energy.rates(row, model))


def analyze(path, partial=False):
    before = pin(path)
    predict, base, files, meta, cases = measure.setup()
    table = audit.continuation.read_rows(path)
    rows = iter(table)
    first = next(rows)
    report = first["report"]
    require(first["event"] == "model" and report["inputs"] == files and report["workers"] == 4
            and all(report[k] == meta[k] for k in measure.KEYS), "Changed column or controls")
    model = read(job.setup.SAVED)
    tested = []
    with patch.object(current, "predict", predict):
        for group, i, p in cases:
            row = next(rows, None)
            if row is None and partial:
                return dict(partial=True, tested=tested)
            require(row and group == row["group"] and i == row["index"] and np.array_equal(p, row["parameters"]),
                    "Changed test position")
            result = replay(p, row, predict, base, report["internal_flux"], model)
            tested.append(dict(group=group, index=i, point=p.tolist(), **result))
    last = next(rows)
    final = last["report"]
    require(last["event"] == "complete" and next(rows, None) is None and final["inputs"] == files
            and final["gas_binding_restored"] and all(final[k] == meta[k] for k in measure.KEYS)
            and all(final[k]["restored"] for k in ("diffgrid_compatibility", "execution_adapter",
                "merged_continuation_execution")), "Unverified physical setup")
    extra = (__file__, audit.recovery.__file__, audit.continuation.__file__, *energy.FILES)
    archive = {}
    for item in (before, *files, *map(pin, extra), report["manifest"]):
        key = str(verify(item).relative_to(ROOT))
        require(archive.setdefault(key, item["sha256"]) == item["sha256"], "Conflicting source")
    successes = [t for t in tested if not t["failed"]]
    return dict(schema="exojax.grid-roots/1", archive=archive, tested=tested,
                roots=len(successes), failures=len(tested)-len(successes),
                energy=energy.summarize([r["energy"] for r in successes]) if successes else None,
                scope="First fresh matrix and six-step updates starting from interpolated log temperatures.",
                spectra_measured=False, prior_support_verified=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.path, partial=args.output is None)
    if args.output:
        with args.output.open("x") as stream:
            print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True), file=stream)
    print([(r["group"], r["index"], r.get("iterations", r.get("error"))) for r in result["tested"]])
