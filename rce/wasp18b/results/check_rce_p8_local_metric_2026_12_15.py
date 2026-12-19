"""Test fixed P7 proposal settings on the measured P8 tangent.

The likelihood is exactly linear in the predicted depths only for this
control. No response in this experiment supplies a physical tree position.
"""

import argparse
from functools import partial
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import analyze_rce_p7_geometry_2026_12_15 as box
import compare_rce_p7_metrics_2026_12_15 as metric
from compare_rce_p7_metrics_2026_12_15 import ROOT, digest, read, require
from correlated import decorrelate


STUDY = ROOT/"mceg/studies/wasp18b"
SEEDS = [20270125, 20270126, 20270127]
CASES = [("covariance", .12, 2), ("covariance", .48, 8)]


def reference(w, residual, p, lo, hi, n):
    center = p+np.linalg.lstsq(w, residual, rcond=None)[0]
    cov = np.linalg.inv(w.T@w)
    mass, mean, variance = box.bounded(center, cov, lo, hi, n)
    upper = hi.copy()
    upper[1] = metric.original.THRESHOLD
    near = box.bounded(center, cov, lo, upper, n)[0]/mass
    require(0. < near < 1. and np.min(np.linalg.eigvalsh(variance)) > 0., "Invalid box integral")
    return dict(box_mean=mean.tolist(), box_sd=np.sqrt(np.diag(variance)).tolist(),
                box_covariance=variance.tolist(), mass=float(mass), near=float(near))


def setup(common, validation):
    require(validation, "No tuning in this control")
    archive = {}

    def record(file):
        file = Path(file).resolve()
        archive[str(file.relative_to(ROOT))] = digest(file)
        return file

    fixed, noise, series, previous = [read(record(STUDY/(k+".json")))
                                     for k in ("fixed", "fixed_noise", "candidate_grids", "metrics")]
    for k in (__file__, box.__file__, metric.__file__, metric.original.__file__, metric.TRIALS,
              ROOT/"results/analyze_rce_p6_reference_2026_12_15.py",
              *(ROOT/"tools/rce"/(name+".py") for name in ("correlated", "nuts", "linear_control", "likelihood"))):
        record(k)
    raw = "results/rce_p7_fixed_2026_12_15.jsonl"
    source = record(ROOT/raw)
    require(archive[raw] == fixed["archive"][raw], "Changed physical run")
    with source.open() as stream:
        previous_run = json.loads(stream.readline())
    settings = fixed["settings"]
    require(fixed["numerical_replay_passed"] and all(previous_run["settings"][k] == value
            for k, value in settings.items()), "Changed physical settings")
    method = previous["selected"]
    require(series["all_responses_verified"] and series["completed_grids"] == [32, 62, 122]
            and noise["observation"] == fixed["observation_sha256"] and not noise["calibration_adopted"]
            and method == read(metric.TRIALS)["selected"] and method["method"] == "covariance"
            and method["step"] == settings["step_size"] == .48
            and previous["matrices"]["covariance"] == settings["inverse_mass"], "Unverified input")
    key, = [k for k in series["archive"] if k.startswith("results/rce_p8_pressure_2026_12_15_122_")
            and k.endswith("_p7.npz")]
    require(digest(record(ROOT/key)) == series["archive"][key], "Changed physical response")
    with np.load(ROOT/key) as data:
        p, f, j = data["parameters"][0], data["prediction"][0], data["spectral_jacobian"]
        y, s = data["observed"], data["sigma"]
    require(np.array_equal(y, previous_run["settings"]["observed"])
            and np.array_equal(s, settings["sigma"]) and np.array_equal(p, series["parameters"])
            and np.array_equal(p, settings["starts"][0]) and j.shape == (121, 3), "Different experiment")
    c = np.eye(len(s))
    if common:
        fitted = noise["tests"]["totality"]["training"]
        b, excess = np.array(fitted["directions"]), np.array(fitted["excess"])
        require(b.shape == (121, 2) and excess.shape == (2,) and np.all(excess >= 0.), "Changed training")
        c += (b*excess)@b.T
    transform, errors = decorrelate(s, c)
    a = np.column_stack((y-f, j))
    reduced = (transform@a)/errors[:, None]
    full = s[:, None]*c*s
    np.testing.assert_allclose(a.T@np.linalg.solve(full, a), reduced.T@reduced, atol=1.e-9, rtol=1.e-11)
    require(abs(2.*np.log(errors).sum()-np.linalg.slogdet(full)[1]) < 1.e-9, "Wrong normalization")
    lo, hi = (np.array(settings[k]) for k in ("lower", "upper"))
    ref, check = [reference(reduced[:, 1:], reduced[:, 0], p, lo, hi, n) for n in (192, 128)]
    for k, value in ref.items():
        np.testing.assert_allclose(value, check[k], atol=1.e-9, rtol=1.e-9)
    cfg = dict(settings, seeds=SEEDS, observed=(transform@y).tolist(), sigma=errors.tolist())
    head = dict(point=p.tolist(), spectrum=(transform@f).tolist(), jacobian=(transform@j).tolist(),
                settings=cfg, probability=ref["near"])
    return head, ref, CASES, dict(covariance=settings["inverse_mass"]), archive


def experiment(mode, base):
    outcomes, archive = {}, {}
    for label in ("diagonal", "common"):
        path = base.with_name(base.name+"_"+label+".jsonl")
        with patch.object(metric, "setup", partial(setup, label=="common")):
            if mode == "run":
                metric.run(path, True)
                continue
            result = metric.review(path, True)
            for key, value in result.pop("archive").items():
                require(archive.setdefault(key, value) == value, "Conflicting controls")
            result["reference"] = metric.setup(True)[1]
            result["transferred"] = result["candidates"][1]["stable"] and not result["candidates"][1]["limited"]
            outcomes[label] = result
    return dict(schema="exojax.candidate-linear-metric/1", archive=archive, tests=outcomes,
                scope="One frozen 122-layer P8 tangent under two fixed error prescriptions. No physical draws.",
                physical_evaluations=0, posterior_validated=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "review"))
    parser.add_argument("base", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    require(bool(args.output) == (args.mode == "review"), "Give a fresh output only for review")
    result = experiment(args.mode, args.base)
    if args.output:
        with args.output.open("x") as file:
            print(json.dumps(result, allow_nan=False, sort_keys=True, indent=2), file=file)
        print({k: r["transferred"] for k, r in result["tests"].items()})
