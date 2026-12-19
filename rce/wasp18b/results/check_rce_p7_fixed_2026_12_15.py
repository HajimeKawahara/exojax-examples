"""Test the selected fixed NUTS proposal on three physical P7 paths.

The linear control supplies only the proposal settings. Every leaf needs its
own nonlinear root, measured spectrum and derivatives at the requested point.
"""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np

import check_rce_p7_current_2026_12_15 as current
import compare_rce_p7_metrics_2026_12_15 as linear
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify

initial, selection = current.initial, current.selection
trial, carry = initial.audit.trial, initial.audit.continuation
METRIC = initial.STUDY/"metrics.json"
SHA = "13bd6fcc0842559ecd1a8002b619aeaec6a56cc2aaa0c38747f0944530143470"
SCOPE = "Three conditional nonlinear P7 transitions with the fixed proposal selected on the linear control."


def experiment():
    meta, original, files = current.experiment()
    control = pin(METRIC)
    require(control["sha256"] == SHA, "Changed validation")
    verified = read(METRIC)
    for path, digest in verified["archive"].items():
        item = dict(path=str(ROOT/path), sha256=digest)
        verify(item)
        files.append(item)
    selected = verified["selected"]
    check = verified["candidates"][-1]
    require(verified["validation"] and not verified["physical_evaluations"]
            and not verified["warmup"] and verified["seeds"] == linear.FRESH
            and check["stable"] and check["depth"] == 8 and not check["limited"]
            and all(check[k] == selected[k] for k in ("method", "step")), "Unverified settings")
    with linear.SPECTRUM.open() as stream:
        old = json.loads(stream.readline())["settings"]
    require(all(original[k] == old[k] for k in ("starts", "observed", "sigma", "lower", "upper")),
            "Changed density inputs or starts")
    matrix = verified["matrices"][check["method"]]
    np.linalg.cholesky(matrix)
    plan = dict(original, warmup=0, draws=1, inverse_mass=matrix, max_depth=check["depth"],
                step_size=check["step"], seeds=verified["seeds"])
    return meta, plan, [*files, control, pin(linear.__file__), pin(__file__)]


@contextmanager
def active(seconds=None):
    original = trial.run

    def launch(record, checkpoint):
        start = monotonic()

        def emit(event, **fields):
            if "report" in fields:
                fields["report"]["scope"] = SCOPE
            record(event, **fields)
            if event == "resolved" and seconds is not None and monotonic()-start >= seconds:
                raise carry.Pause

        if seconds is None:
            original(emit, checkpoint)
        else:
            try:
                original(emit, checkpoint)
            except carry.Pause:
                checkpoint("budget stop after complete spectral batch")

    with current.active(), patch.multiple(initial, experiment=experiment, SCOPE=SCOPE), \
            patch.multiple(trial, experiment=experiment, run=launch):
        yield


def review(source):
    data = selection.analyze("conditional", source)
    draws = [run[0] for run in data["trajectories"]]
    require(len(draws) == 3 and all(len(r) == 1 and r[0]["phase"] == "draw"
            for r in data["trajectories"]) and data["calls"] == 3+sum(r["steps"] for r in draws),
            "Missing calls or unexpected warmup")
    data.update(schema="exojax.rce-fixed/1", proposal_validation=SHA, inference_ready=False,
                full_turns=all(not r["depth_limited"] for r in draws))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "check", "resume", "review"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seconds", type=int, default=20500)
    args = parser.parse_args()
    require(0 < args.seconds <= 22000, "Invalid segment budget")
    with active(args.seconds if args.mode == "run" else None):
        if args.mode == "plan":
            _, plan, inputs = experiment()
            print(plan["starts"], plan["step_size"], plan["max_depth"], len(inputs))
        elif args.mode == "run":
            initial.run(args.path)
        elif args.mode == "resume":
            require(args.output, "A new output is required")
            initial.analyze(args.path, partial=True)
            carry.resume("pilot", args.path, args.output, args.seconds)
        elif args.mode == "check":
            data = initial.analyze(args.path, partial=True)
            print({k: v for k, v in data.items() if k in ("status", "spectra", "nonlinear_corrections")})
        else:
            report = review(args.path)
            if args.output:
                with args.output.open("x") as stream:
                    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False), file=stream)
            print(report["calls"], report["moving_draws"], report["full_turns"])
