"""Test a trilinear initial temperature against the unchanged P7 corrector.

Each point is a separate numerical experiment. A failure remains in the
output, with the attempted states, and precludes a global pass.
"""

import argparse
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np

import check_rce_p7_grid_seed_2026_12_15 as test
from check_rce_p7_grid_seed_2026_12_15 import ROOT, STUDY, bank, current, pin, read, require, verify

job = bank.job
SOURCE = STUDY/"grid_seed.json"
KEYS = ("runtime", "sigma", "observation_sha256", "internal_flux", "manifest", "prior_lower",
        "prior_upper", "parameters")
FAILURES = {"Invalid P7 inputs", "Correction failed", "Invalid chemical equilibrium",
            "Unresolved affine active set", "Cycling linearized active set"}


def setup():
    control = read(SOURCE)
    require(control == test.compare() and control["interpolated_domain_passed"]
            and control["interpolated_equilibria"] == 0, "Stale predictor check")
    initial, base, *_, files, meta, controls = test.design()
    files.extend(map(pin, (__file__, SOURCE, test.__file__)))
    # Include one hot and one cold ray at each C/O end, strictly inside
    # the box and distinct from every archived anchor.
    edges = [3, 18, 9, 24]
    controls["rays"] = [.9*np.asarray(control["anchors"][i]["point"])+.1*base[1] for i in edges]
    for p in controls["rays"]:
        raw, _ = current.predict(base, p)
        require(np.any((np.exp(raw) < 1500.) | (np.exp(raw) > 4500.)), "Expected an invalid first guess")

    def predict(seed, point):
        return initial(point), base[-1]

    return predict, base, files, meta, [(key, n, np.asarray(p))
        for key in ("candidate", "rays", "cells") for n, p in enumerate(controls[key])]


def measure(path):
    start = monotonic()
    predict, base, files, meta, cases = setup()
    report = dict(inputs=files, workers=4)

    def checkpoint(stage):
        print(round(monotonic()-start, 2), stage, flush=True)
        require(monotonic()-start < 25500., "Time budget")

    with path.open("x") as stream:
        def save(event, **data):
            row = job.serializable(dict(event=event, **data))
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)

        with bank.check.centered.opened(report, checkpoint) as (column, context, _):
            internal = float(column.internal_flux)
            report.update(internal_flux=internal)
            require(column.pressure.size == 32 and len(column.ckd) == 8 and all(
                job.serializable(report[k]) == meta[k] for k in KEYS), "Changed physical model")
            forward = job.blocks.prepare(column, context, workers=report["workers"])
            native = job.host.host_solver(column.solver_arguments, dict(column.solver_options,
                max_iterations=1, max_active_set_iterations=1, valid_temperature=column.temperature_valid),
                context.bind(column.evaluate, column))
            save("model", report=report)
            with patch.object(current, "predict", predict):
                for group, index, p in cases:
                    checkpoint(f"begin {group} {index}")
                    attempts = []

                    def observed(x, point, *, derivative):
                        record = dict(x=x, derivative=derivative)
                        attempts.append(record)
                        q, matrix = forward(x, point, derivative=derivative)
                        record.update(q=q, matrix=matrix)
                        return q, matrix

                    try:
                        result = current.solve(base, p, observed, native, internal, checkpoint)
                    except ValueError as exc:
                        if str(exc) not in FAILURES:
                            raise
                        save("failed", group=group, index=index, parameters=p, attempts=attempts, error=str(exc))
                        checkpoint(f"unresolved {group} {index} {exc}")
                    else:
                        save("root", group=group, index=index, **result)
                    checkpoint(f"completed {group} {index}")
        for item in files:
            verify(item)
        save("complete", report=report)
        checkpoint("complete")


def replay_failure(base, p, raw):
    """Reconstruct the attempted temperatures and the exact stopping point."""
    attempts = iter(raw["attempts"])

    def evaluate(x, point, *, derivative):
        r = next(attempts)
        require(r["derivative"] == derivative and np.array_equal(x, r["x"])
                and np.array_equal(point, p), "Changed failed solve")
        if "q" not in r:
            if raw["error"] == "Invalid P7 inputs":
                require(not np.all((1500. <= np.exp(x)) & (np.exp(x) <= 4500.)), "Unverified domain loss")
            else:
                require(raw["error"] == "Invalid chemical equilibrium", "Missing physical quantity")
            raise ValueError(raw["error"])
        return np.asarray(r["q"]), np.asarray(r["matrix"]) if derivative else None

    try:
        current.solve(base, p, evaluate, None, None, lambda _: None)
    except ValueError as exc:
        require(str(exc) == raw["error"] and next(attempts, None) is None, "Different failure")
    else:
        raise ValueError("Did not reproduce failure")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run"))
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.mode == "run":
        measure(args.path)
    else:
        predict, base, files, meta, cases = setup()
        print(len(files), [(group, i, np.exp(predict(base, p)[0]).max()) for group, i, p in cases])
