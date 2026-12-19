"""Locate local sensitivity to the source in the spectrum or its derivative.

All four combinations are tangents with the same origin and physical box.
The crossed combinations are controls only. A change in a tangent mean
is not an estimate of a change in the nonlinear posterior mean.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear
from scipy.special import ndtr

import analyze_rce_p7_geometry_2026_12_15 as box
import analyze_rce_p8_pressure_2026_12_15 as pressure
from analyze_rce_p8_pressure_2026_12_15 import ROOT, pin, read, require, trial, verify


def fit(a, f, j, lo, hi):
    """Solve the bounded problem and check the mass by two integrations."""
    w, r = j/a.sigma[:, None], (a.observed-f)/a.sigma
    require(w.shape == (121, 3) and r.shape == (121,) and np.all(a.sigma > 0.)
            and np.all((lo < a.p) & (a.p < hi))
            and np.isfinite(w).all() and np.isfinite(r).all(), "Invalid local fit")
    offset, _, rank, _ = np.linalg.lstsq(w, r, rcond=None)
    require(rank == 3, "Deficient tangent")
    mean, cov = a.p+offset, np.linalg.inv(w.T@w)
    solve = lsq_linear(w, r, bounds=(lo-a.p, hi-a.p), method="bvls", tol=1.e-13)
    mode = a.p+solve.x
    score = w.T@(r-w@solve.x)
    require(solve.success and np.max(abs(np.clip(mode+score, lo, hi)-mode)) < 1.e-8
            and np.max(abs(w.T@(r-w@offset))) < 1.e-8, "Inconsistent local fit")
    residual = r-w@solve.x
    m, mu, v = box.bounded(mean, cov, lo, hi, 192)
    b, y, z = box.bounded(mean, cov, lo, hi, 128)
    error = float(max(abs(m-b)/m, np.max(abs(mu-y)), np.max(abs(v-z))))
    scale = np.sqrt(np.diag(cov))
    tails = ndtr((lo-mean)/scale)+ndtr((mean-hi)/scale)
    require(error < 1.e-9 and 1.-tails.sum()-1.e-10 <= m <= 1.-max(tails)+1.e-10,
            "Unresolved local integral")
    return dict(mode=mode.tolist(), active=solve.active_mask.tolist(), chi_square=float(residual@residual),
                unbounded_mean=mean.tolist(), mass=float(m), mean=mu.tolist(),
                sd=np.sqrt(np.diag(v)).tolist(), refinement=error)


def changes(a, first, second, lo, hi):
    f, j = first
    g, k = second
    base, depth, response, both = [fit(a, x, y, lo, hi) for x, y in ((f, j), (g, j), (f, k), (g, k))]
    def shift(row):
        return np.subtract(row["mean"], base["mean"])/base["sd"]

    additive = shift(depth)+shift(response)
    return dict(first=base, second=both, depth_only=depth, response_only=response,
                total_shift=shift(both).tolist(), depth_shift=shift(depth).tolist(),
                response_shift=shift(response).tolist(), interaction=(shift(both)-additive).tolist())


def analyze(levels, corrected):
    require(levels and levels == list(trial.LAYERS[:len(levels)]), "Expected ordered pressure grids")
    archive, pairs, prior = {}, [], {}

    def register(item):
        key = str(verify(item).relative_to(ROOT))
        require(archive.setdefault(key, item["sha256"]) == item["sha256"], "Conflicting input")

    for n in levels:
        if corrected:
            a, (_, _, f, j), record, inputs = pressure.evaluate(n)
            require(record["after_equilibration"]["derivative_verified"], "Missing response check")
            for key, digest in inputs.items():
                register(dict(path=str(ROOT/key), sha256=digest))
        else:
            a = trial.anchor(n)
        for item in a.descriptor.values():
            register(item)
        proof = read(verify(a.descriptor["audit"]))
        for key, digest in proof["archive"].items():
            register(dict(path=str(ROOT/key), sha256=digest))
        with verify(a.descriptor["source"]).open() as stream:
            report = json.loads(next(stream))["report"]
        lo, hi = (np.array(report["prior_"+k]) for k in ("lower", "upper"))
        origin = dict(start=a.p.tolist(), observed=a.observed.tolist(), sigma=a.sigma.tolist(),
                      lower=lo.tolist(), upper=hi.tolist())
        if n == 32:
            reference = origin
        require(origin == reference, "Changed observations, start or prior")
        shared = a.default, a.default_jac
        cell = a.prediction, a.j7

        def add(effect, first, second):
            pairs.append(dict(layers=n, effect=effect, **changes(a, first, second, lo, hi)))

        add("source", shared, cell)
        if n == 32:
            original = dict(path=str(ROOT/"mceg/studies/wasp18b/geometry.json"),
                            sha256="e23c6368baefe225682517f7974fc59e5577352c271b51c8e4f4b81e0e028799")
            register(original)
            control = read(verify(original))["rows"][0]
            for key in ("mode", "mean", "sd"):
                np.testing.assert_allclose(pairs[0]["first"][key], control["box_"+key],
                                           rtol=0., atol=1.e-10)
        models = dict(shared=shared, cell=cell)
        if corrected:
            models["corrected"] = f, j
            add("equilibrium", cell, (f, j))
            add("combined", shared, (f, j))
        if prior:
            for name, model in models.items():
                add("refine_"+name, prior[name], model)
        prior = models

    for path in (__file__, box.__file__, pressure.__file__, trial.__file__):
        register(pin(path))
    return dict(schema="exojax.source-fits/1", archive=archive, origin=reference, pairs=pairs,
                corrected=corrected, levels=levels, nonlinear_retrieval=False,
                units="Shifts of bounded tangent means in first-tangent marginal standard deviations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layers", type=int, nargs="+")
    parser.add_argument("--corrected", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.layers, args.corrected)
    if args.output:
        with args.output.open("x") as stream:
            print(json.dumps(result, allow_nan=False, sort_keys=True, indent=2), file=stream)
    for pair in result["pairs"]:
        print(pair["layers"], pair["effect"], np.round(pair["total_shift"], 4),
              np.round(pair["second"]["mean"], 6))
