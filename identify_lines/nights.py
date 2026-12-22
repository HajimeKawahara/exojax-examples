"""Measure any motion of a fixed line response in the 93 atlas exposures."""

from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

from epochs import exposures, residuals, velocity


def test(v, observed, bvc, night, template, rng, modes=None):
    # Compare the same template at the stellar velocity and translated by
    # the change in barycentric correction. Only interpolate model values.
    dv = bvc-bvc.mean()
    x = v[None, :]-dv[:, None]
    model = np.interp(x, v, template, left=np.nan, right=np.nan)
    j = np.searchsorted(v, x).clip(1, len(v)-1)
    model[v[j]-v[j-1] > 4.] = np.nan
    def average(a):
        means = []
        for n in np.unique(night):
            x = a[night == n]
            counts = np.isfinite(x).sum(axis=0)
            means.append(np.nansum(x, axis=0)/np.where(counts, counts, np.nan))
        return np.array(means)
    y, ground = average(observed), average(model)
    valid = np.all(np.isfinite(y+ground), axis=0)
    if valid.sum() < 12:
        return dict(pixels=valid.sum())
    # Remove a different slope and offset each night. Center each wavelength
    # over nights so fixed defects in the published model cancel.
    q, _ = np.linalg.qr(np.column_stack([np.ones(valid.sum()), v[valid]]))
    def project(a):
        b = a[..., valid]
        return b - (b@q)@q.T
    y, ground, star = map(project, [y, ground, template])
    amp = y@star/(star@star)
    def fit(obs, moving):
        g = moving-moving.mean(axis=-2, keepdims=True)
        return (g*obs).sum(axis=(-2, -1))/(g*g).sum(axis=(-2, -1))
    np.testing.assert_allclose(fit(star+ground*.4, ground), .4, atol=1.e-8)
    idx = rng.integers(0, len(y), size=(500, len(y)))
    lo, hi = np.quantile(fit(y[idx], ground[idx]), [.025, .975])
    result = dict(pixels=valid.sum(), nights=len(y), positive=(amp > 0).sum(),
                  amplitude=amp.mean(), moving=fit(y, ground), low=lo, high=hi)
    if modes is not None:
        # Project out the same two continuum modes. Marginalize the changing
        # terrestrial spectrum per night and eliminate an arbitrary fixed
        # spectrum analytically before testing for motion.
        basis = np.linalg.qr(q, mode="complete")[0][:, 2:]
        x = average(np.where(np.isfinite(observed[:, :, None]), modes, np.nan))
        sky = basis.T@x[:, valid, :]/.02
        signal = star@basis
        data = basis.T@np.stack([y, ground], axis=-1)
        for factor, label in [(0., "check"), (1., "sky"), (3., "wide")]:
            weight = np.linalg.inv(np.eye(len(signal))+factor**2*sky@sky.transpose(0, 2, 1))
            fixed = np.linalg.solve(weight.sum(0), (weight@data).sum(0))
            a = data-fixed
            gram = (a.transpose(0, 2, 1)@weight@a).sum(0)
            moving = gram[0, 1]/gram[1, 1]
            amplitude = (signal@fixed)/(signal@signal)
            if factor == 0.:
                np.testing.assert_allclose([moving, amplitude[0]], [result["moving"], amp.mean()])
                continue
            result[label+"_moving"] = moving
            result[label+"_amplitude"] = amplitude[0]
            result[label+"_stationary"] = amplitude[0]-moving*amplitude[1]
    return result


def sky(w, ref, t, bvc, params):
    from telluric import C, V, column_templates
    transmission, slopes = column_templates(t, params)
    velocity_mode = np.gradient(np.log(np.maximum(transmission, 1.e-6)), V)
    x = C*(w[None, :]/t/(1+bvc[:, None]/C)-1.)
    assert x.min() > V[0] and x.max() < V[-1]
    modes = np.vstack([.1*slopes, .3*velocity_mode])
    return ref[None, :, None]*np.stack([np.interp(x, V, s) for s in modes], axis=2)


if __name__ == "__main__":
    prefix, *orders = sys.argv[1:]
    if "--sky" in orders:
        from telluric import VMR, parameters, read_order
        orders.remove("--sky")
        atmosphere = np.load("data/hitran/standard_atmosphere.npz")
        params = [parameters(n, atmosphere) for n in VMR]
    else:
        params = None
    data = pd.concat([pd.read_csv(p).assign(source=p.name.split("_")[0])
                      for p in sorted(Path("mceg/evidence").glob("*_samples.csv"))])
    centers = np.r_[pd.read_csv("table4.csv").rest_um, data.target.unique()]
    rng = np.random.default_rng(312)
    rows = []
    with ZipFile("data/each_epoch_spectra.zip") as archive:
        for m in map(int, orders):
            spectra, bvc, night = exposures(archive, m)
            for c in "AB":
                w, rv, r, _ = residuals(spectra, c, m, centers)
                sub = data[(data.order == m) & (data.component == c)]
                for (source, t), d in sub.groupby(["source", "target"]):
                    v = velocity(w, t, rv)
                    idx = abs(v[:, None]-d.v.values).argmin(axis=0)
                    np.testing.assert_allclose(v[idx], d.v, atol=.001)
                    modes = None if params is None else sky(
                        w[idx], read_order(c, m)[3][idx], t, bvc, params)
                    for name in ("W2024", "doublet", "empirical", "A118", "ppm25", "ppm90",
                                 "endpoints", "F2025", "trend", "link642", "UCL"):
                        if name not in d or not np.isfinite(d[name]).all() or d[name].abs().max() < .005:
                            continue
                        outcome = test(v[idx], r[:, idx], bvc, night, d[name].values, rng, modes)
                        rows.append(dict(component=c, order=m, target=t, source=source,
                                         prediction=name, **outcome))
            print(m, len(rows), flush=True)
    pd.DataFrame(rows).to_csv(prefix+".csv", index=False, float_format="%.9g")
