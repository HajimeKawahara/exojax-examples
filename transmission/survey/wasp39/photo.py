"""Fixed photon-weighted pixel response and clear-gas continua on each grid."""
import json
import os
from pathlib import Path
import sys

import jax
import numpy as np
from astropy.io import fits
from numpy.polynomial.legendre import leggauss

from exojax.database import CdbCIA
from exojax.opacity import OpaCIA, OpaRayleigh
from exojax.utils.constants import c
from exojax.utils.grids import wavenumber_grid
from methods.photon_weighted_response.photon_response import response

from run import digest, WORK

INPUT = WORK/"inputs"
RV = -87.33


def photons(nu):
    w = 1.e4 / nu
    star = fits.getdata(INPUT/"wave.fits") / 1.e4
    flux = fits.getdata(INPUT/"lte05500.fits")
    y = np.interp(w, star, flux*star**2)
    blackbody = w**-3 / np.expm1(14387.77/(5500.*w))
    if w.max() > 5.4:
        use = (w > 5.1) & (w < 5.4)
        tail = w > 5.4
        y[tail] = blackbody[tail] * np.median(y[use] / blackbody[use])
    return y/y.mean()


def optics(grid, data, rv=RV, scale=1., flat=False):
    b = grid["band"]
    nu, _, _ = wavenumber_grid(*grid["bounds"], grid["size"], xsmode="premodit")
    w, d, r = [data[k+b] for k in "wdr"]
    width = scale * c / (r*2.354820045)
    if b == "G":
        # The tabulated FWHM includes one column. Add orbital smearing.
        width = np.sqrt(width**2 - (c*d/w)**2/12. + 6.**2)
    light = np.ones_like(nu) if flat else photons(nu)
    x, q = leggauss({"G": 6, "S": 14, "M": 24}[b])
    pts = 1.e4 / (w[:, None] + .5*d[:, None]*x)
    a = response(nu, pts, q, width, [rv], [1.], light[None, :],
                 extent=6., batch={"G": 128, "S": 32, "M": 4}[b])
    np.testing.assert_allclose(a.weights.sum(1), 1., atol=1.e-12, rtol=0.)
    # Independent integration with twice as many nodes on a few rows.
    x, q = leggauss(2*len(x))
    errors = []
    for i in np.unique(np.linspace(0, len(w)-1, 12, dtype=int)):
        sl = slice(a.start[i], a.start[i]+a.weights.shape[1])
        dw = c*np.log(nu[sl][None, :]*(w[i]+.5*d[i]*x[:, None])/1.e4)
        k = np.exp(-.5*((dw-rv)/width[i])**2)
        row = (q @ (k / k.sum(1, keepdims=True))) * light[sl]
        errors.append(np.abs(row/row.sum()-a.weights[i]).sum())
    print(b, a.weights.shape, "L1", max(errors), flush=True)
    assert max(errors) < 1.e-5
    return nu, a, max(errors)


def continuum(nu, temps):
    cia = np.zeros((len(temps), len(nu)))
    ray = np.zeros(len(nu))
    for gas, frac in (("H2", .8547), ("He", .1453)):
        ray += frac * np.asarray(OpaRayleigh(nu, gas).xsvector())
        db = CdbCIA(str(INPUT/f"H2-{gas}_2011.cia"), nu[[0,-1]])
        op = OpaCIA(db, nu)
        ok = (nu >= float(db.nucia[0])) & (nu <= float(db.nucia[-1]))
        for i, t in enumerate(temps):
            cia[i, ok] += .8547*frac*10.**np.asarray(op.logacia_vector(float(t)))[ok]
    assert np.isfinite(cia).all() and np.isfinite(ray).all()
    return ray, cia


def main(*jobs):
    assert jax.default_backend() == "gpu" and jax.config.x64_enabled
    out = Path(os.environ["W39_JOB"])
    data = np.load(WORK/"coarse1/training.npz")
    records = {}
    for job in jobs:
        grid = json.loads((WORK/job/"grid.json").read_text())
        b = grid["band"]
        nu, a, err = optics(grid, data)
        ray, cia = continuum(nu, grid["temps"])
        p = out/f"{b}.npz"
        np.savez(p, nu=nu, start=a.start, weight=a.weights, ray=ray, cia=cia)
        records[b] = dict(file=digest(p), job=job, L1=err, rv=RV)
    (out/"response.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
