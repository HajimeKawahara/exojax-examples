"""Propagation of time residuals through a linearized transit fit, in ppm."""
import json
import os
from pathlib import Path
import sys

import numpy as np


def flux(t, r, t0, q1, q2):
    import batman
    p = batman.TransitParams()
    p.t0, p.per, p.rp, p.a, p.inc = t0, 5.7214742, r, 18.0923, 89.63105827109803
    p.ecc, p.w = 0., 90.
    p.limb_dark = "quadratic"
    p.u = [2*np.sqrt(q1)*q2, np.sqrt(q1)*(1-2*q2)]
    return batman.TransitModel(p, t, supersample_factor=7, exp_time=18.04/86400).light_curve(p)


def design(t, t0, q):
    # A single fiducial radius for all wavelengths keeps held-out depths out.
    x = np.array([.144, t0, *q])
    dx = np.diag([1.e-5, 3.e-6, 1.e-5, 1.e-5])
    y = flux(t, *x)
    jac = np.array([(flux(t, *(x+h))-flux(t, *(x-h)))/(2*h.sum()) for h in dx])
    return np.stack([jac[0]/(2*x[0]), y, y*(t-t.mean())*24], axis=1), jac[1:]


def influence(root, geom):
    white = np.load(root / "white_fit.npz")
    ld = np.load(root / "coarse_ld_fit.npz")
    spec = np.load(root / "spectral_fit.npz")
    t0 = 60118.448861 + white["white_parameters"][6]
    t0sigma = np.sqrt(white["white_covariance"][6, 6])
    detector, col = geom["d"], geom["col"]
    block = geom["block"]+detector*5
    n = len(col)
    error = np.zeros((n, 1230))
    residual = np.zeros_like(error)
    time = []
    for i in (0, 1):
        prefix = f"white_NRS{i+1}_{i}_"
        np.testing.assert_array_equal(white[prefix+"integration"], np.arange(1, 1231))
        time.append(white[prefix+"time"])
    for k, (det, j) in enumerate(zip(detector, col)):
        name = f"NRS{int(det)+1}"
        key = f"{name}_{j}_{name}_0_"
        np.testing.assert_array_equal(spec[key+"time"], time[int(det)])
        mask = spec[key+"fit_mask"]
        error[k] = np.where(mask, spec[key+"error"], np.inf)
        residual[k] = np.where(mask, spec[key+"residual"], 0.)
    score = np.zeros_like(residual)
    formal = np.zeros(n)
    shared = np.zeros((n, 27))
    fit = np.zeros((13, 3, 1230))
    for j in np.unique(block):
        sel = block == j
        w = 1/error[sel]**2
        name = f"NRS{1+(j>=5)}_{j if j<5 else j-5}"
        q = ld[name+"_parameters"][1:3]
        cov = ld[name+"_covariance"][1:3, 1:3]
        a, g = design(time[int(j>=5)], t0, q)
        fit[j] = a.T
        inv = np.linalg.inv(a.T @ (w[:, :, None]*a))
        influence = (inv[:, 0] @ a.T) * w
        np.testing.assert_allclose((influence @ a)[:, 0], 1, atol=1.e-9)
        formal[sel] = np.sqrt(inv[:, 0, 0])*1.e6
        score[sel] = influence * residual[sel]*1.e6
        response = (influence @ g.T)*1.e6
        shared[sel, 0] = t0sigma*response[:, 0]
        shared[sel, 1+2*j:3+2*j] = response[:, 1:] @ np.linalg.cholesky(cov)
    return dict(score=score, shared=shared, formal=formal, time=time, t0=t0,
                residual=residual.astype("f4"), fit=fit, error=error.astype("f4"))


def chunks(score, length):
    # Synchronized, non-overlapping blocks with shortened end blocks.
    cuts = np.array([3, 411, 784, 880, 822, 1230])  # 785 to 880 excluded
    starts, ends = [], []
    for lo, hi in ((cuts[0], cuts[1]), (cuts[1], cuts[2]), (cuts[3], cuts[5])):
        starts.extend(range(lo, hi, length))
        ends.extend(min(i+length, hi) for i in range(lo, hi, length))
    c = np.pad(score.cumsum(1), ((0, 0), (1, 0)))
    return c[:, ends] - c[:, starts]


def summary(geom, x):
    report = {}
    for j in (0, 1):
        mask = geom["d"] == j
        col, s = geom["col"][mask], x["score"][mask]
        err = np.linalg.norm(s, axis=1)
        level = dict(formal=np.median(x["formal"][mask]), empirical=np.median(err),
                     ratio=np.percentile(err/x["formal"][mask], [5, 50, 95, 100]).tolist(),
                     shared=np.median(np.linalg.norm(x["shared"][mask], axis=1)))
        for length in (1, 10, 20, 40, 80):
            b = chunks(s, length)/err[:, None]
            lag = []
            for k in (1, 2, 3, 4, 5, 6, 8, 12, 16, 32, 64, 128, 256):
                m = col[k:]-col[:-k] == k
                c = np.sum(b[k:]*b[:-k], axis=1)
                lag.append(round(float(np.mean(c[m] if m.sum()>80 else c)), 5))
            level[length] = dict(rms=float(np.sqrt((b*b).sum(1).mean())), lag=lag,
                                 common=float(np.linalg.norm(b.mean(0))))
        report["NRS"+str(j+1)] = level
    return report


if __name__ == "__main__":
    root, dest = map(Path, sys.argv[1:])
    geom = dict(np.load("work/split/train.npz"))
    x = influence(root, geom)
    np.savez(dest/"scores.npz", **x)
    info = summary(geom, x)
    (dest/"noise.json").write_text(json.dumps(info, indent=2)+"\n")
    print(json.dumps(info, indent=1))
    Path(os.environ["MCEG_RESULT"]).write_text(json.dumps(dict(
        summary="Time residuals propagated at fixed radius. Next regularize and validate covariance.",
        metrics={k+"_scatter": dict(value=v["empirical"], unit="ppm") for k, v in info.items()})))
