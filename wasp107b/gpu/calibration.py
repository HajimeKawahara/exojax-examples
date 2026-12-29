"""Synthetic depth injection and calibration audit. No column depths are read."""
import json
import os
from pathlib import Path

import numpy as np
from noise import chunks
from observations import Conditional, inputs, matched, target_mask, total, TARGETS

rng = np.random.default_rng(10724)
g = inputs()
x = dict(np.load("work/noise2/scores.npz"))
c = total(g)
b = g["b"]
cov_bins = b @ c @ b.T
dest = Path(os.environ["MCEG_RESULT"])
report = {}
true = rng.normal(size=len(c))*500.
recovered = np.zeros(len(c))
block = g["block"]+5*g["d"]
for j, data in enumerate(x["fit"]):
    sel = block == j
    w = 1./np.square(x["error"][sel].astype(float))
    design = data.T
    fisher = data @ (w[:,:,None]*design)
    influence = (np.linalg.inv(fisher)[:,0] @ data) * w
    # Synthetic light curves at the common linearization point.
    inject = np.c_[true[sel], rng.normal(size=(sel.sum(),2))*300.] @ data
    recovered[sel] = (influence*inject).sum(1)
    # Orthogonality under the time weights used to fit depth and trend.
    # Check the design explicitly without forming a projection on observed flux.
    np.testing.assert_allclose(influence @ design, np.tile([1.,0.,0.],(sel.sum(),1)), atol=1.e-9)
np.testing.assert_allclose(recovered, true, atol=1.e-7, rtol=0.)
report["max_error_ppm"] = float(abs(true-recovered).max())
report["matched"] = [list(map(lambda a: int(a.sum()),matched(g,t))) for t in (0.,.99)]
for gas in TARGETS:
    k = target_mask(g,gas)
    a = Conditional(g,c,k)
    w = a.whitener
    z = w @ a.project(true)
    cross = w @ (c[k] @ b.T - a.gain @ cov_bins)
    correlation = abs(cross / np.sqrt(np.diag(cov_bins))).max()
    np.testing.assert_allclose(w @ a.cov @ w.T, np.eye(len(w)), atol=2.e-9)
    assert correlation < 2.e-9
    # Check whitening against the full joint covariance.
    gain = w @ a.gain
    op = -gain @ b
    op[:,k] += w
    np.testing.assert_allclose(op @ recovered, z, atol=1.e-8)
    np.testing.assert_allclose(op @ c @ op.T, np.eye(len(w)), atol=3.e-9)
    expected = np.linalg.norm(op @ x["shared"])**2
    # Sensitivity of the typical contrast noise scale to the time block length.
    scales = {}
    for length in (1, 10, 20, 40, 80):
        y = op @ chunks(x["score"],length)
        scales[length] = float(np.sqrt((np.sum(y**2)+expected)/len(w)))
    report[gas] = dict(rows=int(k.sum()),rank=len(w),max_cross=float(correlation),
                       time_scale=scales,synthetic_norm=float(np.linalg.norm(z)))
print(report)
dest.with_name("calibration.json").write_text(json.dumps(report,indent=2))
dest.write_text(json.dumps(dict(
    summary="Synthetic depths recovered and conditional modes verified. Check temporal scale sensitivity.",
    metrics={gas+"_rank":dict(value=report[gas]["rank"],unit="modes") for gas in TARGETS})))
