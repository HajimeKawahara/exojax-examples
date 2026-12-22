"""Check motion with the barycentric velocity correction in the original exposures."""

import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from check_atlas import C, read_order
from profiles import control, velocity


def exposures(archive, m):
    prefix = "each_epoch_spectra/"
    folder = f"Horder{m-98:02d}" if m > 98 else f"Korder{m-71:02d}"
    files = sorted(f for f in archive.namelist()
                   if f.startswith(prefix+"ascii_"+folder+"/") and f.endswith(".txt"))
    jd, bvc = [np.loadtxt(archive.open(prefix+k+".txt")) for k in ["JDs", "BVCs"]]
    # Pair by exposure sequence. File headers and Julian dates differ by minutes.
    assert len(files) == len(jd) == len(bvc) == 93
    spectra = []
    for name, date in zip(files, jd):
        with archive.open(name) as f:
            assert abs(float(f.readline()[1:]) - date) < .012
            spectra.append(np.loadtxt(f))
    return np.array(spectra), bvc, np.floor(jd).astype(int)


def residuals(spectra, component, m, centers):
    w, _, _, baseline, good, _, rv = read_order(component, m)
    controls = good & (w > w[0]+.001) & (w < w[-1]-.001)
    for rest in centers:
        controls &= abs(velocity(w, rest, rv)) > 100
    result, velocities = [], []
    col = 1 if component == "A" else 3
    for spec in spectra:
        x, y, err = spec[:, [0, col, col+1]].T
        assert np.all(np.diff(x) > 0)
        valid = np.isfinite(y) & np.isfinite(err) & (err > 0)
        # Both interpolation endpoints must be usable. Never bridge a mask.
        flux = np.interp(w, x, y)
        sigma = np.interp(w, x, err)
        use = valid & (err < .25)
        valid = good & (np.interp(w, x, use.astype(float), left=0., right=0.) == 1.)
        off = controls & valid
        if off.sum() < 100:
            result.append(np.full_like(w, np.nan))
            velocities.append(np.nan)
            continue
        ref, coeff = control(w, flux, np.hypot(sigma, .02), baseline, off)
        scale = np.median(ref[off]/baseline[off])
        r = np.where(valid, (flux-ref)/scale, np.nan)
        r[abs(r) > .5] = np.nan
        result.append(r)
        velocities.append(coeff[3]/scale)
    return w, rv, np.array(result), np.array(velocities)


def compare(v, r, bvc, night, rng):
    # Use opposing terciles to maximize the drift of a stationary telluric line.
    split = np.argsort(bvc)
    groups = [split[:31], split[-31:]]
    profiles, velocities = [], []
    for idx in groups:
        days = np.unique(night[idx])
        velocities.append(np.mean([bvc[idx[night[idx] == d]].mean() for d in days]))
        means = []
        for d in days:
            values = r[idx[night[idx] == d]]
            n = np.isfinite(values).sum(0)
            means.append(np.nansum(values, axis=0)/np.where(n, n, np.nan))
        means = np.array(means)
        samples = rng.integers(0, len(days), size=(300, len(days)))
        profiles.append(np.vstack([np.nanmean(means, axis=0), np.nanmean(means[samples], axis=1)]))
    delta = velocities[1] - velocities[0]
    low, high = [gaussian_filter1d(p, 1.5, axis=1) for p in profiles]
    # First-order estimate of rigid translation after allowing a constant and
    # contrast difference. The barycentric prediction is +delta, stellar is 0.
    avg, diff = (low+high)/2, high-low
    grad = -np.gradient(avg, v, axis=1)
    def project(x):
        return x-x.mean(axis=1, keepdims=True)
    y, a, g = map(project, [diff, avg, grad])
    g -= a * (g*a).sum(1, keepdims=True)/np.maximum((a*a).sum(1, keepdims=True), 1e-16)
    shift = (g*y).sum(1)/np.maximum((g*g).sum(1), 1e-16)
    return dict(bvc_span=delta, shift=shift[0], lo=np.percentile(shift[1:], 2.5),
                hi=np.percentile(shift[1:], 97.5), rms=np.std(avg[0]))


def main(prefix, orders):
    table = pd.read_csv("table4.csv")
    rng = np.random.default_rng(215)
    rows = []
    with ZipFile("data/each_epoch_spectra.zip") as archive:
        for m in orders:
            spectra, bvc, night = exposures(archive, m)
            for c in "AB":
                w, rv, res, shifts = residuals(spectra, c, m, table.rest_um)
                good = np.isfinite(shifts)
                slope = np.polyfit(bvc[good], shifts[good], 1)[0]
                for rest in table.loc[table.order == m, "rest_um"]:
                    v = velocity(w, rest, rv)
                    use = (abs(v) <= 50) & (np.isfinite(res).sum(0) >= 75)
                    row = dict(component=c, order=m, target=rest, used=good.sum(),
                               ctrl_slope=slope, pixels=use.sum())
                    if use.sum() >= 20 and np.max(np.diff(v[use])) < 4:
                        row.update(compare(v[use], res[:, use], bvc, night, rng))
                    rows.append(row)
            print(m, len(rows), flush=True)
    pd.DataFrame(rows).to_csv(prefix+".csv", index=False, float_format="%.8g")


if __name__ == "__main__":
    main(sys.argv[1], list(map(int, sys.argv[2:])))
