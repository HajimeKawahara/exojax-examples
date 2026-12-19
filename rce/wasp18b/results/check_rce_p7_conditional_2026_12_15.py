"""Short physical trajectory checks on the candidate P7 data reduction.

Every call uses the observed depths, fixed geometry, the stated diagonal
errors and the original prior. This test measures local sampler behavior.
"""

import argparse
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np

import analyze_rce_p7_pilot_2026_12_15 as audit
import measure_rce_p7_candidate_2026_12_15 as start
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify

STUDY = ROOT / "mceg/studies/wasp18b"
SCOPE = "Conditional P7 test of three NUTS paths. No physical branch prior or posterior summary."
SYNTHETIC = audit.trial.experiment


def plan(meta, data, point, jacobian):
    """Freeze the metric and three starting points before the first proposal."""
    lo, hi, sigma = map(np.asarray, (meta["prior_lower"], meta["prior_upper"], meta["sigma"]))
    p = np.asarray(point)
    scale = (p-lo)*(hi-p)/(hi-lo)
    w = jacobian*scale/sigma[:, None]
    precision = w.T@w + np.diag(2*scale/(hi-lo))
    metric = np.linalg.inv(precision)
    z = np.log(p-lo)-np.log(hi-p)
    d = np.linalg.cholesky(metric) @ (np.array([1., -1., 1.])/np.sqrt(3.))
    initial = np.array([lo+(hi-lo)/(1.+np.exp(-z-a*d)) for a in (0., -.5, .5)])
    initial[0] = p
    require(np.isfinite(w).all() and np.all((lo < initial) & (initial < hi)), "Invalid design")
    return dict(lower=lo.tolist(), upper=hi.tolist(), observed=data["observed"], sigma=sigma.tolist(),
                starts=initial.tolist(), inverse_mass=metric.tolist(), seeds=[20261221, 20261222, 20261223],
                warmup=1, draws=2, step_size=.015, max_depth=2, target_accept=.85)


def experiment():
    meta, _, files = SYNTHETIC()
    candidate, data, _, sources, _ = start.inputs()
    require(candidate == meta, "Inconsistent nominal reference")
    calibration, center = (STUDY / name for name in ("recovery.json", "candidate.json"))
    a, b = read(calibration), read(center)
    require(a["passed"] and a["calibration"]["archived_prior_draws"] == 4 and len(a["results"]) == 2
            and all(v["passed"] and len(v["runs"]) == 3 for v in a["results"])
            and b["proposed_start_checked"] and b["repeat"]["identical"], "Preflight unavailable")
    files += [*sources, *map(pin, (__file__, audit.__file__, calibration, center))]
    for report in (a, b):
        for path, digest in report["archive"].items():
            source = dict(path=str(ROOT/path), sha256=digest)
            verify(source)
            files.append(source)
    records = [path for path in b["archive"] if path.endswith(".jsonl") and "candidate_" in path]
    require(len(records) == 1, "Ambiguous initialization")
    control = audit.continuation.read_rows(ROOT/records[0])
    r = [v for v in control if v["event"] == "resolved"][2]
    require(r["points"] == [b["candidate"]], "Missing measured center")
    return meta, plan(meta, data, b["candidate"], np.asarray(r["response"][0])), files


def analyze(source, partial):
    with patch.object(audit.trial, "experiment", experiment):
        result = audit.analyze(source, partial)
    if result.get("status") == "incomplete":
        return result
    rows = audit.continuation.read_rows(source)
    require(rows[0]["report"]["scope"] == rows[-1]["report"]["scope"] == SCOPE,
            "Mislabeled physical trajectory")
    settings = result["settings"]
    observed = settings.pop("observed")
    chi = []
    for r in rows:
        if r["event"] == "resolved":
            chi.extend(np.sum(((np.asarray(r["prediction"])-observed)/settings["sigma"])**2, axis=1))
    require(len(chi) == result["independent_states"] and np.isfinite(chi).all(), "Incomplete fit checks")
    result.update(schema="exojax.rce-conditional/1", scope=SCOPE, candidate_data=True,
                  chi_square_range=[float(min(chi)), float(max(chi))],
                  observation_sha256=rows[0]["report"]["observation_sha256"])
    return result


def run(path):
    clock = monotonic()
    with path.open("x") as stream:
        def checkpoint(stage):
            elapsed = monotonic()-clock
            print(round(elapsed, 2), stage, flush=True)
            require(elapsed < 25500., "Reached diagnostic time budget")

        def record(event, **fields):
            if "report" in fields:
                fields["report"]["scope"] = SCOPE
            row = dict(event=event, elapsed_s=monotonic()-clock, **fields)
            print(json.dumps(audit.trial.job.serializable(row), allow_nan=False), file=stream, flush=True)

        try:
            with patch.object(audit.trial, "experiment", experiment):
                audit.trial.run(record, checkpoint)
        except Exception as exc:
            record("failed", error=str(exc))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "run", "review"])
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "plan":
        print(experiment()[1]["starts"])
    elif args.mode == "run":
        run(args.path)
    else:
        report = analyze(args.path, args.output is None)
        if args.output:
            with args.output.open("x") as f:
                print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False), file=f)
        print({k: v for k, v in report.items() if not isinstance(v, (dict, list))})
