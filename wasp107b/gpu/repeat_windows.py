"""Forecast replication of three already selected residuals on independent visits.

Use a fresh error allocation. No test of the data used to choose the windows.
Pointwise envelopes also cover arbitrary mixtures in projected transit area.
"""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import betaincinv, ndtr, ndtri

from criteria import rate
from forecast import ROOT, read
from miri import spectra
from transfer import tables
from transport import continuum, kernels, remove
from visits import BANDS, rebin


def envelope(h, models, ratios):
    # A chord fraction acts linearly. Use both endpoints. Interpolate over
    # the disk fraction with a bound from the maximum second derivative.
    peak = h @ models
    margin = 0.
    for x, hi in zip(ratios.T-1., (.1, .2)):
        for chord in (0., hi):
            a = 1.+chord*x
            f = np.linspace(0., hi, 41)
            w = (h*a) / (1.+f[:, None]*x)
            curvature = 2.*(np.abs(h)*a*x*x / np.minimum(1., 1.+hi*x)**3) @ models
            bound = (hi/40.)**2 * curvature / 8.
            margin = max(margin, np.max(bound))
            peak = np.maximum(peak, np.max(w @ models, axis=0) + bound)
    return peak, margin


def plan(gap, sd, z):
    if gap <= 0.:
        return {}
    k = -ndtri(.00125)
    n = int(np.ceil(((k+ndtri(.81))*sd/gap)**2))
    d = gap*np.sqrt(n)/sd
    # Two common size events and at most twelve power events.
    size = [rate(s*z > k) for s in (1., -1.)]
    power = [rate(s*z+d > k) for s in (1., -1.)]
    upper = max(betaincinv(r["count"]+1, len(z)-r["count"], 1.-.05/14.) for r in size)
    lower = min(betaincinv(r["count"], len(z)-r["count"]+1, .05/14.) for r in power)
    assert upper <= .0015 and lower >= .8
    return dict(required_sd_ppm=gap/(k+ndtri(.8)), equivalents=n,
                previous_power=ndtr(gap*np.sqrt(n-1)/sd-k) if n > 1 else None,
                size=size, power=power, size_upper=upper, power_lower=lower)


if __name__ == "__main__":
    path = Path(os.environ["MCEG_RESULT"])
    scan = json.loads((ROOT/"jointAudit/residuals.json").read_text())
    data = {k: next(v for label, _, v in tables(k) if label == "primary") for k in BANDS}
    np.testing.assert_allclose(next(spectra(True))[1][:, :22], data["MIRI"][0])
    length = len(np.load(ROOT/"score/released.npy")) + sum(len(v[1]) for v in data.values())
    bank = {}
    for job in sys.argv[1:]:
        for name, y in read(job+"/fits.npz").items():
            if name.endswith("_y"):
                assert len(y) in (length, length+19) and np.all(y > 0.)
                bank[job+"/"+name] = y[:length]
    spectra_set = np.column_stack(list(bank.values()))
    z = np.random.default_rng(1076891).normal(size=2000000)
    results, metrics = {}, {}
    for key, band, law, sign in (("water", "SOSS", "reported", 1.),
                                 ("long", "MIRI", "reported", 1.),
                                 ("sulfur", "MIRI", "correlated", -1.)):
        edges, y, err = data[band]
        w = edges.mean(0)
        n = length - sum(len(data[b][1]) for b in list(BANDS)[list(BANDS).index(band):])
        model = spectra_set[n:n+len(y)]
        if band == "SOSS":
            t = read("regSOSS/predictions.npz")
            ratios = rebin(dict(edges=t["edges"], spectra=t["spots"]), edges)
        else:
            t = read("miriStar/ratios.npz")
            np.testing.assert_allclose(w, t["w"])
            ratios = t["ratio"][:, [list(t["temp"]).index(t0) for t0 in (3400, 4000)]]
        tag = "correlated_uniform" if law == "correlated" else "columns_uniform"
        a, b = scan[tag]["regions"][band]["um"]
        laws = kernels(err)
        l = np.linalg.cholesky(laws[law])
        x = continuum(w, BANDS[band][2])
        u = remove(solve_triangular(l, x, lower=True), ((w >= a) & (w <= b)).astype(float))
        h = solve_triangular(l.T, u)
        h *= sign/h[h > 0.].sum()
        np.testing.assert_allclose(h @ x, 0., atol=1.e-10)
        sd = max(np.sqrt(h @ c @ h) for c in laws.values())
        peak, margin = envelope(h, model, ratios)
        gap = h @ y - peak.max()
        reference = "jointGrid/"+scan[tag]["label"]+"_y"
        row = dict(band=band, um=[a,b], direction=sign, models=len(bank), weights=h.tolist(),
                   reference=h @ (y - bank[reference][n:n+len(y)]), observed=h @ y,
                   quiet_max=max(h @ model), max_with_spots=peak.max(), interpolation_ppm=margin,
                   closest=list(bank)[peak.argmax()], gap=gap, worst_sd_ppm=sd,
                   full=plan(gap, sd, z), half=plan(gap/2., sd, z))
        results[key] = row
        metrics[key] = dict(value=gap, unit="ppm")
        print(key, len(bank), row["reference"], gap, sd, flush=True)
    path.with_name("windows.json").write_text(json.dumps(results, indent=2))
    path.write_text(json.dumps(dict(summary="Future precision for full and half persistence beyond the fitted spectral library. Conditional design only.", metrics=metrics)))
