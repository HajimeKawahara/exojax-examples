"""Replay the archived P7 opacity trial with the original float64 parameters."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np

import check_rce_p7_line_window_2026_12_15 as trial
from check_rce_p7_line_window_2026_12_15 import ROOT, pin, require, resident

OLD = ROOT/"results/rce_p7_line_window_2026_12_15.jsonl"
LOG = OLD.with_suffix(".log")
STOP = "isfinite requires ndarray or scalar arguments, got <class 'list'> at position 0"
PREPARE = resident.prepare


def parameters(points):
    p = np.asarray(points)
    require(p.dtype == np.float64 and p.ndim == 2 and p.shape[1] == 3 and len(p)
            and np.all(np.isfinite(p)) and p.tolist() == points, "Invalid decoded parameters")
    return p


def prepare(column):
    evaluate = PREPARE(column)

    def run(temperatures, points, derivatives, on_chunk):
        return evaluate(temperatures, parameters(points), derivatives, on_chunk)

    return run


def check():
    require(pin(OLD)["sha256"] == "6a7179b5936d5a6faa0fc493b9596fdb9193afce8e696235890ed12689f57530"
            and pin(LOG)["sha256"] == "c645f64d2a0bc4981cdc27cf3c50da5737729fd4cab20b35b6a8ed3c35a26ec1"
            and STOP in LOG.read_text(), "Changed failed attempt")
    first, = map(json.loads, OLD.read_text().splitlines())
    records, meta, files = trial.inputs()
    require(first["event"] == "model" and first["report"]["inputs"] == files
            and all(first["report"][k] == meta[k] for k in trial.KEYS), "Changed reference")
    try:
        jnp.isfinite(records[0][0]["parameters"])
    except TypeError as exc:
        require(STOP in str(exc), "Different failure")
    else:
        raise ValueError("Missing list error")
    for _, group in trial.DESIGN:
        p = parameters([records[i][0]["parameters"] for i in group])
        require(jnp.all(jnp.isfinite(p)), "Invalid batch")
    return [*trial.FILES, OLD, LOG, __file__]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "review"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with patch.object(trial, "FILES", check()), patch.object(resident, "prepare", prepare):
        if args.mode == "run":
            trial.measure(args.path)
        elif args.mode == "plan":
            print(len(trial.inputs()[2]), trial.DESIGN)
        else:
            report = dict(trial.review(args.path), initial_spectra=0, initial_error=STOP)
            if args.output:
                with args.output.open("x") as stream:
                    print(json.dumps(report, indent=2, allow_nan=False, sort_keys=True), file=stream)
            print(report["checks"], report["retained_bytes"])
