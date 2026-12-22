"""Fit an order outside protected windows and predict paired line changes."""

import numpy as np
import pandas as pd
from scipy.linalg import cholesky_banded, solve_banded
from scipy.optimize import least_squares

from exojax.postproc.spin_rotation import convolve_rigid_rotation
from exojax.rt.emis import ArtEmisPure
from exojax.utils.information import orthramp

from catalog import BASE, states
from check_atlas import C, read_order
from opacity import G, MMW, water_lines, xs
from profiles import control, fwhm, modes, velocity


def whitening(residual, sigma, controls, lag=20):
    """Shrink a tapered autocovariance estimated only on off-target pixels."""
    z = np.where(controls, np.clip(residual/sigma, -3, 3), 0.)
    rho = np.correlate(z, z, mode="full")[len(z)-1:len(z)+lag]
    rho = rho / rho[0] * (1 - np.arange(lag+1)/(lag+1))
    rho[1:] *= .85

    def transform(mask, diagonal=False):
        idx = np.flatnonzero(mask)
        n = len(idx)
        band = np.zeros((min(n, lag+1), n))
        band[0] = 1.
        if not diagonal:
            for k in range(1, len(band)):
                gap = idx[k:] - idx[:-k]
                band[k, :-k] = np.r_[rho, 0.][gap.clip(max=lag+1)]
        chol = cholesky_banded(band, lower=True)

        def apply(a):
            scale = sigma[idx] if a.ndim == 1 else sigma[idx, None]
            return solve_banded((len(band)-1, 0), chol, a[idx]/scale)
        return apply

    return transform, rho


class Order:
    def __init__(self, component, m, extra=(), background=None):
        self.component, self.m = component, m
        w, self.y, err, published, self.good, rotation, self.rv = read_order(component, m)
        self.wave = w
        self.sigma = np.hypot(err, .016 if component == "A" else .014)
        self.nu = 1e4 * (1 + self.rv/C) / w
        self.bg = b = (dict(np.load(f"data/op_{component}{m}.npz"))
                       if background is None else background)
        self.grid = b["grid"]
        self.lines = water_lines(self.grid, b["cutoff"], b["wings"])
        self.art = ArtEmisPure(.003, 40., len(b["temp"]), nu_grid=self.grid, nstream=4)
        np.testing.assert_allclose(b["pressure"], self.art.pressure)
        self.units = np.asarray(self.art.opacity_profile_xs(
            np.ones((len(b["temp"]), 1)), np.ones(len(b["temp"])), MMW, G))
        # Exclude every Table 4 center, including overlapping orders, plus the
        # companion sites selected by the flux-independent catalogue trial.
        centers = np.r_[pd.read_csv("table4.csv").rest_um, extra]
        mask = self.good & (w > w[0]+.001) & (w < w[-1]-.001)
        for rest in centers:
            mask &= abs(velocity(w, rest, self.rv)) > 100
        self.keep = mask
        if mask.sum() < 100:
            raise ValueError(f"Insufficient controls for {component}{m}: {mask.sum()}")
        self.ref, self.cal = control(w, self.y, self.sigma, published, mask)
        self.whiten, self.rho = whitening(self.y-self.ref, self.sigma, mask)
        step = C * np.log(self.grid[1]/self.grid[0])
        v = np.arange(-int(60/step), int(60/step)+1) * step
        ip = np.exp(-4*np.log(2)*(v/fwhm(1e4/np.mean(self.grid)))**2)
        kernel = np.asarray(convolve_rigid_rotation(ip, v, rotation))
        self.kernel = kernel / kernel.sum()
        self.x = (w - w.mean()) / np.ptp(w)
        self.fit()

    def optical_depth(self, params):
        water, co, pc = np.exp(params[:3]) * [5e-4, 7e-4, 4.]
        b = self.bg
        return b["cia"] + water*b["h2o"] + co*b["co"] + b["cloud"] / pc**2

    def emit(self, dtau):
        return np.asarray(self.art.run(dtau, self.bg["temp"]))

    def observe(self, flux, params):
        dv, norm, tilt, curve = params[3:]
        continuum = np.exp(norm + tilt*self.x + curve*self.x**2)
        blurred = np.convolve(flux, self.kernel, mode="same")
        return continuum * np.interp(self.nu*(1+dv/C), self.grid, blurred)

    def predict(self, params):
        return self.observe(self.emit(self.optical_depth(params)), params)

    def fit(self):
        start = np.zeros(7)
        start[4] = np.log(np.median(self.y[self.keep]/self.predict(start)[self.keep]))
        scale = np.array([.8, .8, .8, 1., .5, .3, .3])

        def loss(p):
            res = ((self.y-self.predict(p))/self.sigma)[self.keep]
            return np.r_[res, (p-start)/scale]

        bounds = np.array([1.8, 1.8, 1.8, 3., 2., 1., 1.])
        result = least_squares(loss, start, loss="soft_l1", bounds=(start-bounds, start+bounds),
                               ftol=1e-7, max_nfev=60)
        if not result.success:
            raise ValueError(result.message)
        self.p = result.x
        self.tau = self.optical_depth(self.p)
        self.flux = self.emit(self.tau)
        self.direct = self.observe(self.flux, self.p)
        steps = np.eye(7)[:3] * .01
        self.jac = np.column_stack([modes(C*np.log(self.wave), self.ref)] +
                                   [(self.predict(self.p+step)-self.direct)/.01 for step in steps])

    def absorption(self, lines):
        b = self.bg
        cross = xs(self.grid, lines, BASE, b["temp"], b["pressure"], b["h2"], b["wings"])
        return self.units * cross * 5e-4 * np.exp(self.p[0])

    def response(self, dtau):
        modified = self.tau + dtau
        if modified.min() < -1e-8:
            raise ValueError("Attempted subtraction of excess absorption")
        return self.observe(self.emit(np.maximum(modified, 0.)) - self.flux, self.p)

    def level_response(self, corrections):
        """Apply delta E to every occurrence of a state, including lower states."""
        l = self.lines
        old = l[l.u.isin(corrections) | l.l.isin(corrections)]
        if not len(old):
            return np.zeros_like(self.y)
        du = old.u.map(corrections).fillna(0.)
        dl = old.l.map(corrections).fillna(0.)
        new = old.assign(nu=old.nu + du-dl, el=old.el + dl)
        return self.response(self.absorption(new)-self.absorption(old))

    def mask(self, rest):
        return self.good & (abs(velocity(self.wave, rest, self.rv)) <= 50)

    def gains(self, core, response, diagonal=False):
        transform = self.whiten(core, diagonal)
        g = transform(response)
        return [np.sum(g * (2*transform(self.y-baseline)[:, None]-g), axis=0)
                for baseline in (self.ref, self.direct)]

    def rank(self, core, response, diagonal=False):
        transform = self.whiten(self.keep | core, diagonal)
        r = transform(self.y-self.ref)
        result = orthramp(r, transform(self.jac), transform(response), np.ones(len(r)))
        return {key: np.asarray(result[key]) for key in ("q", "eta", "amplitude", "delta_chi2")}

    def diagnostics(self):
        water, co, pc = np.exp(self.p[:3]) * [5e-4, 7e-4, 4.]
        def rms(x):
            return np.sqrt(np.mean(x[self.keep]**2))
        return dict(component=self.component, order=self.m, controls=self.keep.sum(),
                    rv_published=self.cal[3], rv_direct=self.p[3], h2o=water, co=co, pc_bar=pc,
                    rms_ref=rms(self.y-self.ref), rms_direct=rms(self.y-self.direct),
                    rms_models=rms(self.direct-self.ref), rho1=self.rho[1])


def updates(threshold=.03):
    z = states()
    change = z["w24"] - z["pok"]
    keep = (abs(change) >= threshold) & (z["werr"] <= .05) & (z["nlab"] >= 2)
    return dict(zip(np.flatnonzero(keep), change[keep]))
