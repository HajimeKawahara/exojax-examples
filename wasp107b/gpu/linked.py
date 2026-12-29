"""Profile carbon isotope ratios shared by CO and CO2 or varied separately."""
import json
import os
from pathlib import Path
import sys

from hapi import abundance
import jax.numpy as jnp
import numpy as np

from carbon import prediction
from detector import response
from forecast import ROOT, read
from observations import inputs, matched, means, Observation, total
from refits import extraction
from retrieval import fit, Fit


def run(stress=False):
    dest = Path(os.environ["MCEG_RESULT"])
    g, y = inputs(), np.load(ROOT / "score/released.npy")
    c = total(g, "correlated")
    native = Observation(y, c, g["wave"], mask=g["use"])
    low = means(g, c)
    strict = Observation(y, c, g["wave"], mask=matched(g, .99)[1])
    public, inst = read("singData/public.npz"), read("responseA/detector.npz")
    ref, prior = read("isoNative/fits.npz"), read("carbon/fits.npz")
    engine = prediction(inst["nu"])
    a, b = np.array([[abundance(i, j) for i in (5, 2)] for j in (1, 2)])
    results, metrics = {}, {}
    cases = [
        ("native", native, "pairedNative", "reference_uniform"),
        ("means", low, "pairedMeans", "reference_uniform"),
        ("strict", strict, "pairedNative", "strict_uniform"),
        ("colored", native, "isoNative", "color"),
        ("Fig2", extraction(public, "sing"), "singFits", "sing_uniform"),
    ]
    if stress:
        old = json.loads((ROOT / "carbonLink/profiles.json").read_text())["tests"]["native"]["linked"]
        def outside(left, right):
            return g["use"] & ((g["wave"] < left) | (g["wave"] > right))
        masks = dict(guard=g["use"] & ~g["guard"], no43=outside(4.15, 4.45), no46=outside(4.50, 5.00))
        cases = [(name, Observation(y, c, g["wave"], mask=mask), "pairedNative", "reference_uniform")
                 for name, mask in masks.items()]
        cases.extend((name, native, "pairedNative", "reference_uniform") for name in
                     ("smooth", "red", "blue", "plus", "minus", "wide", "narrow"))
    for case, obs, table, key in cases:
        q = Fit.read(read(table + "/fits.npz"), key)
        start, weights = inst["start"], inst["weights"]
        if case == "Fig2":
            start, weights = response(inst["nu"], g, public=(public["wave"], public["width"]), order=16)
        if stress and case not in masks:
            start, weights = response(inst["nu"], g, variant=case)
        start, weights = jnp.asarray(start), jnp.asarray(weights)
        def model(p, scale):
            return np.asarray(engine(p, ref["uniform_f"], scale, start, weights))
        if stress:
            q = fit(obs, lambda p: model(p, np.ones(3)), q.p, q.free, name=case, maxiter=150)
            assert q.status > 0
        else:
            np.testing.assert_allclose(model(q.p, np.ones(3)), q.y, atol=.0001, rtol=0.)
        if case in ("native", "means"):
            zero = Fit.read(prior, case + "_no13CO")
            np.testing.assert_allclose(model(zero.p, np.array([0., 1., 1.])), zero.y, atol=.0001, rtol=0.)
        rows = results[case] = {}
        for gas, change in (("linked", [1, 1]), ("CO", [1, 0]), ("CO2", [0, 1])):
            if stress and gas != "linked":
                continue
            profile = rows[gas] = {}
            for r in (1., 0., .125, .25, .5, 2., 4., 8., 16., 32., 64.):
                if stress and r not in (0., .5, 1., 4., 16.):
                    continue
                ratio = np.where(change, r, 1.)
                co, co2 = ratio * (a + b) / (a + ratio * b)
                scale = np.array([co, 1., co2])
                label = f"{case}_{gas}_{r}"
                calc = lambda p: model(p, scale)
                sol = q if r == 1. else fit(obs, calc, q.p, q.free, name=label, maxiter=150)
                if stress and r != 1.:
                    alt = fit(obs, calc, np.array(old[str(r)]["parameters"]), q.free, name=label + "_second",
                              maxiter=150)
                    sol = min((v for v in (sol, alt) if v.status > 0), key=lambda v: v.cost)
                assert sol.status > 0
                row = dict(delta=float(sol.cost - q.cost), parameters=sol.p.tolist())
                if case in ("native", "means", "colored"):
                    def extra(z):
                        return sum(s * np.sum(d.residual(z)**2) for s, d in ((1, native), (-1, low)))
                    row["extra"] = float(extra(sol.y) - extra(q.y))
                profile[str(r)] = row
            metrics[case + "_" + gas] = dict(value=-min(x["delta"] for x in profile.values()), unit="chi2")
        dest.with_name("profiles.json").write_text(json.dumps(dict(reference=(a/b).tolist(), tests=results), indent=2))
    dest.write_text(json.dumps(dict(summary="Profiled carbon isotope sharing. Treat the ratio grid and its endpoints as exploratory.", metrics=metrics)))


if __name__ == "__main__":
    run(sys.argv[1:] == ["stress"])
