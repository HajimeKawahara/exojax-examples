"""Stress the joint residuals with wavelength shifts and nonuniform stellar coverage.

Use only released data. The windows have already been selected. Fit once
with all channels and once without the selected contrast. Keep both joint
atmospheres fixed and vary the star independently in each visit.
"""
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

from forecast import ROOT, read
from joint import compile_grid, inputs, released
from retrieval import factors
from transport import continuum, kernels, remove
from visits import BANDS, rebin


def check(band, data, models, shifts, law, interval):
    edges, y, err = data
    w = edges.mean(0)
    if band == "MIRI":
        star = read("miriStar/ratios.npz")
        np.testing.assert_allclose(w, star["w"])
        ratio = star["ratio"][:, [list(star["temp"]).index(t) for t in (3400, 4000)]]
    else:
        star = read("reg" + band + "/predictions.npz")
        ratio = rebin(dict(edges=star["edges"], spectra=star["spots"]), edges)
    # Hold the stellar color ratios at the nominal sampling.
    choices, predictions = [], []
    for shift, m in zip(shifts, models):
        for t, hi, contrast in zip((3400, 4000), (.10, .20), ratio.T - 1.):
            for disk in np.linspace(0., hi, 11):
                for chord in np.linspace(0., hi, 11):
                    choices.append((shift, t, disk, chord))
                    predictions.append(m * (1. + chord * contrast) / (1. + disk * contrast))
    l = np.linalg.cholesky(kernels(err)[law])
    x = solve_triangular(l, continuum(w, BANDS[band][2]), lower=True)
    residuals = remove(x, solve_triangular(l, (y - predictions).T, lower=True))
    u = remove(x, ((w >= interval[0]) & (w <= interval[1])).astype(float))
    u /= np.linalg.norm(u)
    h = solve_triangular(l.T, u)
    scale = 1. / h[h > 0.].sum()
    z = u @ residuals
    q = np.sum(residuals**2, axis=0)
    outside = q - z*z
    np.testing.assert_allclose(outside, np.sum((residuals - np.outer(u, z))**2, axis=0))
    shift, _, disk, chord = np.array(choices).T
    def row(i):
        dw, t, f, g = choices[i]
        return dict(shift_um=dw, temperature=t, disk=f, chord=g,
                    q=q[i], outside=outside[i], residual_ppm=z[i]*scale)
    out = dict(window=interval, sd_ppm=scale, base=row(0))
    for name, mask in dict(wavelength=disk == chord, stellar=shift == 0., both=q >= 0.).items():
        out[name] = dict(full=row(np.argmin(np.where(mask, q, np.inf))),
                         partial=row(np.argmin(np.where(mask, outside, np.inf))))
    return out


if __name__ == "__main__":
    path = Path(os.environ["MCEG_RESULT"])
    g, data, fit = inputs(), released(), read("jointGrid/fits.npz")
    scan = json.loads((ROOT / "jointAudit/residuals.json").read_text())
    shifts, grid = {}, {}
    for k, (edges, y, err) in data.items():
        shifts[k] = np.r_[0., np.arange(1, 5), np.arange(-1, -5, -1)] * np.median(edges[1]-edges[0])/8.
        grid[k] = (np.hstack([edges + s for s in shifts[k]]), np.tile(y, 9), np.tile(err, 9))
    tables, predict, pressure = compile_grid([480], g, grid)
    results, metrics = {}, {}
    for tag, law in (("columns_uniform", "reported"), ("correlated_uniform", "correlated")):
        col = scan[tag]["label"]
        assert col.endswith("_480")
        model = np.asarray(predict(fit[col+"_p"], factors(pressure), tuple(tables[480])))
        start = offset = len(g["wave"])
        for k, (_, y, _) in data.items():
            n = len(y)
            m = model[start:start+9*n].reshape(9, n)
            np.testing.assert_allclose(m[0], fit[col+"_y"][offset:offset+n], rtol=0., atol=.01)
            interval = scan[tag]["regions"][k]["um"]
            result = check(k, data[k], m, shifts[k], law, interval)
            results[k+"_"+law] = result
            gain = result["base"]["q"] - result["both"]["full"]["q"]
            metrics[k+"_"+law] = dict(value=gain, unit="deviance")
            print(k, law, gain, result["both"], flush=True)
            start += 9*n
            offset += n
        assert start == len(model) and offset == len(fit[col+"_y"])
    path.with_name("windows.json").write_text(json.dumps(results, indent=2))
    path.write_text(json.dumps(dict(summary="Selected window predictions with and without fitting the contrast. Fixed planets, exploratory only.", metrics=metrics)))
