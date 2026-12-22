"""Re-score archived nonlinear responses under nuisance and position controls."""

from types import SimpleNamespace
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.linalg import toeplitz

from check_atlas import C, read_order
from exojax.utils.information import orthramp_gaussian
from family import SITES, followup
from joint import sky_modes
from model import whitening
from profiles import control, velocity
from telluric import VMR, column_templates, parameters


def controls(component, m, centers):
    w, y, err, f, good, _, rv = read_order(component, m)
    sigma = np.hypot(err, .016 if component == "A" else .014)
    keep = good & (w > w[0]+.001) & (w < w[-1]-.001)
    for rest in centers:
        keep &= abs(velocity(w, rest, rv)) > 100
    ref, _ = control(w, y, sigma, f, keep)
    whiten, rho = whitening(y-ref, sigma, keep)
    return SimpleNamespace(wave=w, rv=rv, ref=ref, r=y-ref, sigma=sigma, good=good,
                           keep=keep, whiten=whiten, rho=rho)


def shifts(model, idx, response):
    """Preserve the native pixel gaps of this target at every translated site."""
    gap = idx-idx[0]
    i = np.arange(len(model.r)-gap[-1])[:, None]+gap
    i = i[model.keep[i].all(axis=1) | (i[:, 0] == idx[0])]
    covariance = toeplitz(np.pad(model.rho, (0, max(0, gap[-1]+1-len(model.rho)))))
    precision = np.linalg.inv(covariance[gap[:, None], gap[None, :]])
    g = response/model.sigma[i]
    gain = ((2*model.r[i]/model.sigma[i]-g)*(g @ precision)).sum(1)
    return pd.Series(gain, index=i[:, 0]-idx[0]), gap[-1]+1


def compare(model, rest, sample, prediction, sky):
    v = velocity(model.wave, rest, model.rv)
    mask = model.good & (abs(v) <= 50)
    idx = np.flatnonzero(mask)
    np.testing.assert_allclose(v[idx], sample.v, atol=1e-6)
    np.testing.assert_allclose(model.r[idx], sample.residual, atol=1e-7)
    response = sample[prediction].values
    g = np.zeros_like(v)
    g[mask] = response
    transform = model.whiten(mask)
    _, nuisance = sky_modes(model, rest, *sky)
    # Compare Gaussian sky and calibration errors with additional unbounded
    # local continuum, slope and velocity modes. Pad only the zero rows.
    pad = 64-mask.sum()
    def project(x):
        return np.pad(transform(x), ((0, pad), (0, 0)))
    fixed = model.ref
    local = np.column_stack([fixed, fixed*v/50., np.gradient(fixed, v)])
    args = (np.pad(transform(model.r), (0, pad)), project(g[:, None]))
    metrics = {}
    for label, modes in [("", local[:, :0]), ("free_", local)]:
        o = orthramp_gaussian(args[0], project(modes), args[1], np.ones(64),
                               gaussian_modes=project(nuisance))
        metrics[label+"fixed"] = float(2*o["score"][0]-o["q"][0])
        for key in ["q", "eta", "amplitude", "delta_objective"]:
            metrics[label+key] = float(o[key][0])
    return metrics, *shifts(model, idx, response)


def run(prefix, names):
    atmosphere = np.load("data/hitran/standard_atmosphere.npz")
    params = [parameters(name, atmosphere) for name in VMR]
    with ZipFile("data/each_epoch_spectra.zip") as archive:
        bvc = np.loadtxt(archive.open("each_epoch_spectra/BVCs.txt"))
    outputs, offsets = [], []
    for name in names:
        sites = followup() if name.startswith("test") else SITES
        if name.startswith("pin"):
            from anchors import groups
            sites = groups()[0]
        centers = np.r_[pd.read_csv("table4.csv").rest_um,
                        [s[0] for group in sites.values() for s in group]]
        data = pd.read_csv(f"mceg/evidence/{name}_samples.csv")
        scored = pd.read_csv(f"mceg/evidence/{name}_fixed.csv")
        for m, order in data.groupby("order"):
            models = {c: controls(c, m, centers) for c in "AB"}
            for (rest, level), sample in order.groupby(["target", "level"]):
                # Recover the unrounded companion center from the trial design.
                center, = [s[0] for s in sites[m] if s[1] == level and abs(s[0]-rest) < 1e-8]
                sky = (*column_templates(center, params), bvc)
                subset = scored[(scored.order == m) & (scored.target == rest) &
                                (scored["mode"] == "marginal")]
                for name_pred, scores in subset.groupby("prediction"):
                    key = dict(order=m, target=rest, level=level, prediction=name_pred)
                    gains, span = {}, 0
                    for row in scores.itertuples():
                        c = row.component
                        result, gains[c], n = compare(models[c], center,
                            sample[sample.component == c], name_pred, sky)
                        np.testing.assert_allclose(result["fixed"], row.joint, atol=1.e-5)
                        outputs.append(dict(**key, component=c, **result))
                        span = max(span, n)
                    if len(gains) == 2:
                        paired = (gains["A"]+gains["B"]).dropna()
                        null = paired.drop(0)
                        if null.empty:
                            continue
                        disjoint, last = 0, -np.inf
                        for shift in sorted(null.index):
                            if shift-last >= span:
                                disjoint, last = disjoint+1, shift
                        offsets.append(dict(**key, fixed=paired[0], translations=len(null),
                                            disjoint=disjoint, exceed=(null >= paired[0]).sum(),
                                            p95=null.quantile(.95), maximum=null.max()))
            print(name, m, len(outputs), flush=True)
    pd.DataFrame(outputs).to_csv(prefix+"_orth.csv", index=False, float_format="%.9g")
    pd.DataFrame(offsets).to_csv(prefix+"_null.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:])
