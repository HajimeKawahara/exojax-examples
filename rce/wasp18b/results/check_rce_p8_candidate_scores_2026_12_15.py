"""Check the logit density on the measured P8 stencils with two fixed error models.

The local tangent supplies only the derivative at each measured center.
All finite differences use the four separate equilibria and 121-bin spectra.
The training prescription is fixed before reading these differences.
"""

import argparse
import json
from pathlib import Path

import jax
import numpy as np

import check_rce_p7_fixed_noise_2026_12_15 as noise
import check_rce_p8_candidate_path_2026_12_15 as path
import correlated
import restart_rce_p8_pressure_2026_12_15 as extended
import likelihood
import linear_control
import nuts
from check_rce_p8_candidate_path_2026_12_15 import ROOT, grid, pin, read, require, verify


STUDY = path.METRIC.parent


def score(points, spectra, jac, y, s, lo, hi, c):
    """Compare JAX at the center with a covariance solve and nonlinear differences."""
    p = points[0]
    u = (p-lo)/(hi-lo)
    scale = (hi-lo)*u*(1.-u)
    r = spectra-y
    direction = grid.DIRECTION
    steps = grid.dense.STEPS
    expected = np.array([p, *[p+sign*h*direction for h in steps for sign in (-1, 1)]])
    require(np.array_equal(points, expected) and np.all((points > lo) & (points < hi))
            and r.shape == (5, 121) and jac.shape == (121, 3) and jax.config.x64_enabled, "Wrong stencil")
    cov = s[:, None]*c*s
    sign, determinant = np.linalg.slogdet(cov)
    scaled = np.linalg.solve(cov, r.T).T
    require(sign == 1, "Invalid covariance")
    chi = float(r[0]@scaled[0])

    def prior(x):
        return np.sum(np.log((x-lo)/(hi-lo))+np.log((hi-x)/(hi-lo)))

    value = prior(p)-.5*(chi+len(s)*np.log(2*np.pi)+determinant)
    gradient = -scale*(jac.T@scaled[0])+1.-2.*u
    transform, errors = correlated.decorrelate(s, c)
    density = linear_control.density(p, transform@r[0], transform@jac, np.zeros_like(s), errors)
    target = nuts.transformed(density, lo, hi)
    (energy, _), g = jax.value_and_grad(target, has_aux=True)(np.log(p-lo)-np.log(hi-p))
    dv = float(abs(value+energy))
    dg = float(np.max(abs(gradient+g)/(1.+abs(gradient))))
    require(max(dv, dg) < 1.e-8, "Logit density or score mismatch")
    slope = float(gradient@(direction/scale))
    checks = []
    for i, h in enumerate(steps):
        a, b = 2*i+1, 2*i+2
        change = prior(points[b])-prior(points[a])-.5*(r[b]-r[a])@(scaled[b]+scaled[a])
        diff = float(change/(2*h))
        error = abs(diff-slope)/(.005+.005*abs(slope))
        checks.append(dict(step=h, slope=diff, normalized_error=error))
    return dict(chi_square=chi, log_density=float(value), logit_score=gradient.tolist(), direction=slope,
                density_error=dv, scaled_score_error=dg, checks=checks,
                passed=all(row["normalized_error"] <= 1. for row in checks))


def analyze(include_path):
    archive = {}

    def register(f):
        entry = pin(f)
        key = str(verify(entry).relative_to(ROOT))
        require(archive.setdefault(key, entry["sha256"]) == entry["sha256"], "Conflicting input")
        return f

    def source(name):
        item = read(register(STUDY/(name+".json")))
        for key, digest in item["archive"].items():
            require(archive.setdefault(key, digest) == digest, "Different input")
            verify(dict(path=str(ROOT/key), sha256=digest))
        return item

    training = source("fixed_noise")
    series = source("candidate_grids")
    require(series["all_responses_verified"] and series["completed_grids"] == list(path.trial.LAYERS)
            and not training["calibration_adopted"], "Uncertified pressure comparison")
    a = path.trial.anchor(122)
    lo, hi = (np.array(a.config[k]) for k in ("prior_lower", "prior_upper"))
    c = noise.covariance(training["tests"]["totality"]["training"])
    require(training["observation"] == read(path.trial.checked.ARCHIVE)["observation"]
            and np.array_equal(a.sigma, training["sigma"]) and np.array_equal(a.p, series["parameters"]),
            "Observation or origin changed")
    labels = [(extended.tag(n), series, a.p) for n in path.trial.LAYERS]
    if include_path:
        run = source("candidate_path")
        require(run["layers"] == 122 and run["run"]["status"] == "complete"
                and all(m["derivative_verified"] for m in run["measurements"]), "Incomplete tree")
        labels.extend((f"candidate_path_2026_12_15_122_{i}", run, m["parameters"])
                      for i, m in enumerate(run["measurements"]))
    rows = []
    for tag, receipt, expected in labels:
        key = "results/rce_p8_"+tag+"_p7.npz"
        with np.load(verify(dict(path=str(ROOT/key), sha256=receipt["archive"][key]))) as data:
            p, f, j = data["parameters"], data["prediction"], data["spectral_jacobian"]
            require(np.array_equal(p[0], expected) and np.array_equal(data["observed"], a.observed)
                    and np.array_equal(data["sigma"], a.sigma), "Changed data")
            row = dict(tag=tag, parameters=p[0].tolist())
            for name, model in (("diagonal", np.eye(len(c))), ("common", c)):
                row[name] = score(p, f, j, a.observed, a.sigma, lo, hi, model)
            rows.append(row)
    for module in (noise, path, grid, extended, correlated, likelihood, linear_control, nuts):
        register(module.__file__)
    register(__file__)
    return dict(schema="exojax.candidate-scores/1", archive=archive, cases=rows, include_path=include_path,
                direction=grid.DIRECTION.tolist(), observation=training["observation"],
                passed=all(row[k]["passed"] for row in rows for k in ("diagonal", "common")),
                calibration_adopted=False, posterior_verified=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.path)
    if args.output:
        with args.output.open("x") as out:
            print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=out)
    for row in result["cases"]:
        print(row["tag"], [r["normalized_error"] for k in ("diagonal", "common") for r in row[k]["checks"]])
