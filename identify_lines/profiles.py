"""Measure A's published residuals before inspecting the corresponding B pixels."""

import csv
import sys

import numpy as np
from scipy.optimize import least_squares

from check_atlas import C, read_order
from exojax.postproc.spin_rotation import convolve_rigid_rotation
from exojax.utils.information import orthramp


def fwhm(wave):
    """Ishikawa et al. Eqs. 1 and 2 in km/s for vacuum wavelengths in microns."""
    slope, intercept = (9.80, 9.82) if wave < 1.85 else (10.01, 13.82)
    return C * 1e-5 * (slope - intercept / wave)


def velocity(wave, rest, rv):
    return C * (wave / (rest * (1 + rv / C)) - 1)


def modes(v, model):
    """Quadratic continuum, velocity, added variance and contrast."""
    t = (v - v.mean()) / np.ptp(v)
    grad = np.gradient(model, v)
    return np.column_stack([model, model*t, model*t*t, -grad, np.gradient(grad, v)/2, model-1])


def control(wave, flux, sigma, model, mask):
    design = modes(C * np.log(wave), model)
    a = design[mask] / sigma[mask, None]
    b = (flux - model)[mask] / sigma[mask]
    fit = least_squares(lambda x: a @ x - b, np.zeros(a.shape[1]), loss="soft_l1")
    return model + design @ fit.x, fit.x


def describe(order, targets, writer):
    wave, flux, err, model, good, vsini, rv = read_order("A", order)
    sigma = np.hypot(err, 0.016)
    keep = good & (wave - wave[0] > .001) & (wave[-1] - wave > .001)
    for rest in targets:
        keep &= abs(velocity(wave, rest, rv)) > 100
    ref, coef = control(wave, flux, sigma, model, keep)
    grid = np.linspace(-100, 100, 801)
    for rest in targets:
        v = velocity(wave, rest, rv)
        use = good & (abs(v) <= 50)
        ip = np.exp(-4 * np.log(2) * (grid / fwhm(rest))**2)
        profile = np.asarray(convolve_rigid_rotation(ip, grid, vsini))
        kernel = profile / profile.max()
        response = np.column_stack([np.interp(v[use], grid, y)
                                    for y in (kernel, np.gradient(kernel, grid))])
        r = (flux - ref)[use]
        result = orthramp(r, np.ones((use.sum(), 1)), response, sigma[use])
        low, high = np.argmin(r), np.argmax(r)
        values = [coef[3], coef[4], np.std((flux-ref)[keep]), v[use][low], r[low],
                  v[use][high], r[high], *result["amplitude"], *result["delta_chi2"]]
        writer.writerow([order, f"{rest:.5f}", keep.sum(), use.sum(),
                         *(f"{x:.5f}" for x in values)])


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["order", "rest_um", "controls", "pixels", "dv_kms", "dvar_kms2",
                     "rms", "v_min", "minimum", "v_max", "maximum", "peak", "dipole",
                     "gain_peak", "gain_dipole"])
    with open("table4.csv") as f:
        rows = list(csv.DictReader(f))
    for m in sys.argv[1:]:
        describe(m, [float(row["rest_um"]) for row in rows if row["order"] == m], writer)
