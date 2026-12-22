"""Transfer water corrections to the T6 spectrum and both Tannock et al. models."""

import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from exojax.postproc.spin_rotation import convolve_rigid_rotation
from exojax.rt.emis import ArtEmisPure
from exojax.utils.information import orthramp

from check_atlas import C
from family import SITES, followup, predictions
from model import Order, whitening
from opacity import G, MMW, OpaCIA, cia, water_lines
from profiles import velocity


class WaterPatch(Order):
    """Fractional high-resolution response around a T6 line before broadening."""

    def __init__(self, rest):
        self.grid = 1e4/rest * np.exp(np.arange(-200, 201)*.75/C)
        self.art = art = ArtEmisPure(.003, 40., 24, nu_grid=self.grid, nstream=4)
        p = np.asarray(art.pressure)
        t = np.maximum(1050.*p**.10, 600.)
        self.bg = dict(temp=t, pressure=p, h2=.85, wings=1.)
        self.units = np.asarray(art.opacity_profile_xs(np.ones((24, 1)), np.ones(24), MMW, G))
        self.p = [0.]  # Water mole fraction 5e-4.
        self.y = np.zeros_like(self.grid)
        self.lines = water_lines(self.grid)
        self.tau = self.absorption(self.lines) + (2*np.asarray(art.dParr)*p/6.**2)[:, None]
        for partner, fraction in [("H2", .85), ("He", .15)]:
            x = OpaCIA(cia(partner), self.grid).logacia_matrix(t)
            self.tau += np.asarray(art.opacity_profile_cia(x, t, .85, fraction, MMW, G))
        self.flux = self.emit(self.tau)

    def observe(self, flux, params):
        return flux/self.flux


def calibrate(data, bobcat, centers):
    w, y, err, _ = data
    good = np.isfinite(y+err) & (err > 0) & (err < .05)
    keep = good & (w > w[0]+.001) & (w < w[-1]-.001)
    for center in centers:
        keep &= abs(velocity(w, center, 6.1)) > 100
    assert keep.sum() >= 100
    grid = np.exp(np.arange(np.log(w[0])-.001, np.log(w[-1])+.001, .5/C))
    high = np.interp(grid, *bobcat)
    high *= np.median(y[keep])/np.median(np.interp(w[keep], grid, high))
    x = (w-w.mean())/np.ptp(w)
    v = np.arange(-60., 60.1, .5)
    ip = np.exp(-4*np.log(2)*(v*45000/C)**2)
    def render(p, flux):
        rv, rotation, norm, tilt, curve = p
        kernel = np.asarray(convolve_rigid_rotation(ip, v, rotation))
        model = np.convolve(flux, kernel/kernel.sum(), mode="same")
        return np.interp(w/(1+rv/C), grid, model)*np.exp(norm+tilt*x+curve*x*x)
    start = np.array([6.1, 22.5, 0., 0., 0.])
    def loss(p):
        r = (y-render(p, high))/np.hypot(err, .01)
        return np.r_[r[keep], (p-start)/[.5, .9, .5, .4, .5]]
    width = np.array([4., 5., 1., 1., 2.])
    fit = least_squares(loss, start, loss="soft_l1", bounds=(start-width, start+width))
    assert fit.success
    ref = render(fit.x, high)
    r = y-ref
    scatter = 1.4826*np.median(abs(r[keep]-np.median(r[keep])))
    sigma = np.hypot(err, max(.005, scatter))
    whiten, _ = whitening(r, sigma, keep)
    diag = dict(controls=keep.sum(), rv=fit.x[0], rotation=fit.x[1], scatter=scatter)
    def response(patch, change):
        ratio = np.interp(grid, 1e4/patch.grid[::-1], change[::-1], left=0., right=0.)
        return render(fit.x, high*ratio)
    return good, ref, r, sigma, whiten, diag, response


def run(prefix, orders, sites=SITES, predict=predictions):
    meta = json.loads(Path("data/tannock-dataverse.json").read_text())["data"]["latestVersion"]
    centers = np.r_[pd.read_csv("table4.csv").rest_um,
                    [s[0] for group in sites.values() for s in group]]
    rows, profiles = [], []
    with ZipFile("data/tannock.zip") as z:
        for f in meta["files"]:
            d = f["dataFile"]
            assert hashlib.md5(z.read(d["filename"])).hexdigest() == d["md5"]
        bobcats = {t: np.loadtxt(z.open(f"Bobcat_Alternate_A_Model_teff{t}logg5.txt"))[::-1].T
                   for t in (1000, 1100)}
        for m in orders:
            file, = [n for n in z.namelist() if n.endswith(f"order_{m:03}.txt")]
            data = np.loadtxt(z.open(file), delimiter=",", unpack=True)
            w = data[0]
            calibrated = {t: calibrate(data, b, centers) for t, b in bobcats.items()}
            for site in sites[m]:
                rest, level, *_ = site
                patch = WaterPatch(rest)
                for name, shifts in predict(site):
                    ratio = patch.level_response(shifts)
                    for t, (good, ref, r, sigma, whiten, diag, response) in calibrated.items():
                        v = velocity(w, rest, diag["rv"])
                        core = good & (abs(v) <= 50)
                        key = dict(order=m, target=rest, level=level, prediction=name, teff=t)
                        row = dict(**key, **diag, pixels=core.sum())
                        rows.append(row)
                        if core.sum() < 12:
                            continue
                        delta = response(patch, ratio)
                        transform = whiten(core)
                        g, y = transform(delta), transform(r)
                        result = orthramp(y, transform(ref[:, None]), g[:, None], np.ones(len(g)))
                        row.update(fixed=g @ (2*y-g), sensitivity=np.linalg.norm(g),
                                   amplitude=float(result["amplitude"][0]),
                                   projected=float(result["delta_chi2"][0]))
                        profiles.append(pd.DataFrame(dict(**key, v=v[core], residual=r[core],
                                                   sigma=sigma[core], delta=delta[core])))
            print(m, len(rows), flush=True)
    pd.DataFrame(rows).to_csv(prefix+"_scores.csv", index=False, float_format="%.9g")
    pd.concat(profiles).to_csv(prefix+"_profiles.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    args = sys.argv[2:]
    orders = [int(m) for m in args if not m.startswith("--")]
    if "--anchors" in args:
        from anchors import groups, predict
        run(sys.argv[1], orders, groups()[0], predict)
    else:
        run(sys.argv[1], orders, followup() if "--followup" in args else SITES)
