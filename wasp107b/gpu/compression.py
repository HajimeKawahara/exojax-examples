"""Compare a few correlated contrasts plus the measured means with all columns."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp

from forecast import ROOT, read
from observations import inputs, total
from odds import MODELS
from predictive import CASES, directions


def update(f, key, floor, keep, y, cov, model):
    i = list(f["labels"]).index(key)
    use = np.min(f["points"][:, f["gas"]], axis=1) >= floor
    low, high = f["log_weights"][use, i:i+2].T
    hi = high - logsumexp(high)
    resid = y[keep] - f["marks"][use][:, keep]
    L = np.linalg.cholesky(cov[np.ix_(keep, keep)])
    r = solve_triangular(L, resid.T, lower=True)
    z_low, z_high = f["log_evidence"][i:i+2]
    extra = (low + z_low) - (high + z_high)
    prev, out = np.zeros(len(low)), {}
    for n in (0, 2, 5, 15):
        cost = .5*(r[:n]**2).sum(0)
        assert np.all(cost >= prev-1.e-9)
        assert np.all((cost <= extra+1.e-6) | (low < -1.e20))
        prev = cost
        lw = low-cost
        lw -= logsumexp(lw)
        w = np.exp(lw)
        row = dict(change=logsumexp(low-cost)-logsumexp(low), ess=1./(w@w), peak=w.max(),
                   kl=np.exp(hi)@(hi-lw))
        if model == "uniform":
            for k, j in (("T", 1), ("CO", 5), ("CH4", 6)):
                row[k] = float(np.quantile(f["points"][use, j], .5, weights=w, method="inverted_cdf"))
        out[n] = row
    return out


def run(jobs):
    path = Path(os.environ["MCEG_RESULT"])
    ref = json.loads((ROOT/"odds/comparison.json").read_text())
    g = inputs()
    c = total(g, "correlated")
    v, labels, start = directions(g, c)
    y = v@np.load(ROOT/"score/released.npy")-start
    cov = v@c@v.T
    results, metrics = {}, {}
    assert len(jobs) == len(ref)*len(MODELS)
    for j in range(0, len(jobs), 3):
        rep = jobs[j]
        draws = {k:read(job+"/posterior.npz") for k, job in zip(MODELS, jobs[j:j+3])}
        for f in draws.values():
            np.testing.assert_array_equal(labels, f["directions"])
        for key in CASES:
            main = [list(labels).index(key+"_no"+k) for k in ("CO","CH4","H2O","CO2","SO2")]
            keep = main + [k for k,s in enumerate(labels) if s.startswith(key+"_") and k not in main]
            assert len(keep) == 15
            for floor in (-12,-9):
                base = ref[rep][str(floor)]
                high = "native" if key=="means" else "strictNative"
                rows = {m:update(f,key,floor,keep,y,cov,m) for m,f in draws.items()}
                np.testing.assert_allclose(rows["uniform"][0]["kl"],base["models"]["uniform"][high]["information"])
                for n, row in rows["uniform"].items():
                    row["log_bf"] = {k:d[key]+row["change"]-rows["no"+k][n]["change"]
                                     for k,d in base["log_bf"].items()}
                results[rep+"_"+key+str(floor)] = rows
                if floor==-12:
                    metrics[rep+"_"+key] = dict(value=rows["uniform"][15]["kl"],unit="nat")
    path.with_name("compression.json").write_text(json.dumps(results,indent=2))
    path.write_text(json.dumps(dict(summary="Posterior divergence and gas comparisons after restoring 2, 5 or 15 linear contrasts to the means.",metrics=metrics)))


if __name__ == "__main__":
    run(sys.argv[1:])
