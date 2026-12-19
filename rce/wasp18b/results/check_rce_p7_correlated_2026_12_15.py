"""Repeat the three fixed P7 transitions with one covariance trained on both baselines."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import check_rce_p7_fixed_2026_12_15 as base
import check_rce_p7_fixed_noise_2026_12_15 as noise
import correlated
from check_rce_p7_fixed_2026_12_15 import ROOT, initial, trial, carry, pin, read, require, verify

SCOPE = "Three conditional P7 transitions with fixed common errors. Single visit sensitivity test."
SHA = "d06f3184233956990386c38cbdbb26ad9b453099baff2e4b55a6f631af934d13"


def inputs():
    meta, original, files = base.experiment()
    source = initial.STUDY/"fixed_noise.json"
    control = pin(source)
    require(control["sha256"] == SHA, "Changed covariance trial")
    study = read(source)
    model = study["tests"]["totality"]["training"]
    require(study["observation"] == meta["observation_sha256"] and study["sigma"] == original["sigma"]
            and set(model["pools"]) == {"before", "after"} and not study["calibration_adopted"],
            "Changed observation or training pools")
    for key, digest in study["archive"].items():
        item = dict(path=str(ROOT/key), sha256=digest)
        verify(item)
        files.append(item)
    files.extend([control, pin(__file__)])
    s, y = map(np.asarray, (original["sigma"], original["observed"]))
    c = noise.covariance(model)
    t, d = correlated.decorrelate(s, c)
    plan = dict(original, observed=np.zeros_like(y).tolist(), sigma=d.tolist())
    return (meta, plan, files), y, t, c*s[:, None]*s


@contextmanager
def active(seconds=None):
    setup, y, t, covariance = inputs()
    shared = trial.controls.check.shared
    prepare = shared.prepare

    def experiment():
        return setup

    def transformed(column):
        measure = prepare(column)

        def spectra(*args):
            f, j, diagnostics = measure(*args)
            return (np.array([t@(v-y) for v in f]), np.array([t@g for g in j]),
                    dict(diagnostics, raw_prediction=f, raw_response=j))
        return spectra

    with patch.object(base, "SCOPE", SCOPE), base.active(seconds), \
            patch.object(initial, "experiment", experiment), patch.object(trial, "experiment", experiment), \
            patch.object(shared, "prepare", transformed):
        yield y, t, covariance


def check(source, y, t, covariance, *, complete):
    """Replay the dynamics and proposal selection by solving in the original depth units."""
    before = pin(source)
    rows = carry.read_rows(source)
    plan = rows[0]["settings"]
    d = np.asarray(plan["sigma"])
    sign, logdet = np.linalg.slogdet(covariance)
    require(sign == 1, "Invalid covariance")
    log_norm = logdet+len(d)*np.log(2*np.pi)

    def likelihood(point, f, j):
        r = f-y
        w = np.linalg.solve(covariance, r)
        return -.5*(r@w+log_norm), -j.T@w

    report = base.review(source) if complete else initial.analyze(source, partial=True)
    bank, errors = {}, []
    for row in rows:
        if row["event"] != "resolved":
            continue
        detail = row["diagnostics"]
        trial.accept(row["points"], detail["raw_prediction"], detail["raw_response"], detail, bank)
        for p, residual, jac in zip(row["points"], row["prediction"], row["response"], strict=True):
            f, j = bank[tuple(p)]
            require(np.array_equal(t@(f-y), residual) and np.array_equal(t@j, jac), "Changed spectral map")
            value, grad = likelihood(p, f, j)
            logp = -.5*np.sum((residual/d)**2+np.log(2*np.pi*d**2))
            score = -np.asarray(jac).T@(residual/d**2)
            errors.append([abs(value-logp), np.max(abs(grad-score)/(1.+abs(grad)))])
    require(len(bank) == report.get("independent_states", report.get("spectra"))
            and np.max(errors, initial=0.) < 1.e-8 and before == pin(source), "Inconsistent spectral audit")
    if complete:
        for i, run in enumerate(rows[-1]["runs"]):
            tree = initial.audit.trajectory_audit.check(plan, i, run, bank, likelihood=likelihood)
            chosen = base.selection.selection.check(plan, i, run, bank, likelihood=likelihood)
            require(tree[0]["retained"] == report["trajectories"][i][0]["retained"]
                    == chosen["checks"][0]["retained"], "Changed draw")
        report.update(schema="exojax.rce-correlated/1", covariance_trial=SHA, direct_replay=True,
                      maximum_density_error=max(r[0] for r in errors), maximum_score_error=max(r[1] for r in errors))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "check", "resume", "review"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seconds", type=int, default=20500)
    args = parser.parse_args()
    require(0 < args.seconds <= 22000, "Invalid segment budget")
    with active(args.seconds if args.mode == "run" else None) as control:
        if args.mode == "plan":
            _, plan, files = initial.experiment()
            print(plan["starts"], plan["step_size"], plan["max_depth"], len(files))
        elif args.mode == "run":
            initial.run(args.path)
        else:
            data = check(args.path, *control, complete=args.mode == "review")
            if args.mode == "resume":
                require(args.output, "A new output is required")
                carry.resume("pilot", args.path, args.output, args.seconds)
            elif args.mode == "review" and args.output:
                with args.output.open("x") as stream:
                    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False), file=stream)
            print({k: v for k, v in data.items() if k in ("status", "spectra", "calls", "moving_draws", "full_turns")})
