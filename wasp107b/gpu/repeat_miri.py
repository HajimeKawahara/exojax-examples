"""Design a prospective MIRI contrast with a common sign across reductions."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize

from forecast import ROOT, read
from miri import spectra
from repeat_windows import envelope, plan
from transport import continuum, kernels, remove
from visits import rebin


def choose(basis, targets, models, laws, ratios, z):
    # Optimize using a few spot fractions. Bound the resulting direction
    # again over the continuous ranges before assigning any precision.
    c = laws["correlated"]
    v = basis @ np.linalg.inv(np.linalg.cholesky(basis.T @ c @ basis).T)
    cov = np.stack([v.T @ m @ v for m in laws.values()])
    bank = [models]
    for x, hi in zip(ratios.T-1., (.1, .2)):
        bank.extend((models*(1.+hi*x[:, None]), models/(1.+hi*x[:, None])))
    center = models[:, :1]
    a = (targets-center).T @ v
    b = (np.column_stack(bank)-center).T @ v
    # Maximize lower target minus upper model with unit noise in every law.
    constraints = np.vstack([np.c_[-np.ones(len(a)), np.zeros(len(a)), a],
                             np.c_[np.zeros(len(b)), np.ones(len(b)), -b]])
    obj = np.r_[-1., 1., np.zeros(v.shape[1])]
    result = minimize(lambda p: p @ obj, np.zeros(len(obj)), jac=lambda p: obj, method="SLSQP",
        constraints=[dict(type="ineq", fun=lambda p: constraints @ p, jac=lambda p: constraints),
                     dict(type="ineq", fun=lambda p: 1.-(cov @ p[2:]) @ p[2:],
                          jac=lambda p: np.pad(-2.*(cov @ p[2:]), ((0,0),(2,0))))],
        options=dict(ftol=1.e-9, maxiter=400))
    row = dict(status=str(result.message), candidate_gap=-result.fun)
    if -result.fun < 1.e-6:
        return row
    h = v @ result.x[2:]
    h *= 2./np.abs(h).sum()
    sd = max(np.sqrt(h @ m @ h) for m in laws.values())
    peak, margin = envelope(h, models, ratios)
    low, high = min(h @ targets), max(peak)
    gap = low-high
    row.update(weights=h.tolist(), target_min=low, measured=h @ targets[:, 0], model_max=high,
               interpolation_ppm=margin, worst_sd_ppm=sd, gap=gap, separation=gap/sd,
               full=plan(gap, sd, z), half=plan(gap/2., sd, z))
    return row


if __name__ == "__main__":
    path = Path(os.environ["MCEG_RESULT"])
    earlier = json.loads((ROOT/"futureWindows/windows.json").read_text())
    (_, edges, y, err), *other = spectra()
    n = len(y)
    library = []
    for job in sys.argv[1:]:
        size = 41 if job in ("jointExtra", "jointDust") else n
        library.extend(v[-size:][:n] for k, v in read(job+"/fits.npz").items() if k.endswith("_y"))
    models = np.column_stack(library)
    assert len(library) == earlier["long"]["models"]
    star = read("miriStar/ratios.npz")
    ratios = star["ratio"][:, [list(star["temp"]).index(t) for t in (3400, 4000)]]
    table = read("regMIRI/predictions.npz")
    grid = rebin(table, edges).reshape(n, -1)
    targets = [y]
    for _, e, depth, _ in other:
        # Transport residuals off a quadratic on each slightly rounded grid.
        r = depth[:, None] - rebin(table, e).reshape(n, -1)
        targets.append(grid + remove(continuum(e.mean(0), 2), r))
    targets = np.column_stack(targets)
    x = continuum(edges.mean(0), 2)
    windows = np.column_stack([earlier[k]["weights"] for k in ("long", "sulfur")])
    for i, k in enumerate(("long", "sulfur")):
        peak, _ = envelope(windows[:, i], models, ratios)
        np.testing.assert_allclose(max(peak), earlier[k]["max_with_spots"], atol=1.e-7)
    omit = np.isin(np.round(edges.mean(0), 3), [6.567, 7.318])
    assert sum(omit) == 2
    bases = dict(pair=windows, full=null_space(x.T), omit=null_space(np.c_[x, np.eye(n)[:, omit]].T))
    z = np.random.default_rng(1076892).normal(size=2000000)
    rows, metrics = {}, {}
    for name, basis in bases.items():
        r = rows[name] = choose(basis, targets, models, kernels(err), ratios, z)
        if "weights" in r:
            np.testing.assert_allclose(np.asarray(r["weights"]) @ x, 0., atol=1.e-10)
            metrics[name] = dict(value=r["gap"], unit="ppm")
        print(name, r["status"], r.get("gap"), r.get("separation"), flush=True)
    path.with_name("design.json").write_text(json.dumps(rows, indent=2))
    path.write_text(json.dumps(dict(summary="MIRI repeat design on spent data. Future precision conditional on persistence of a fitted residual pattern.", metrics=metrics)))
