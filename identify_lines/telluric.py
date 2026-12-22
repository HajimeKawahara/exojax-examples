"""Estimate possible terrestrial residuals under a generic Gemini South column."""

from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.special import voigt_profile

from check_atlas import C, read_order
from exojax.database.core.broadening import doppler_sigma, gamma_hitran, gamma_natural
from exojax.utils.constants import Patm
from hitran_lines import DTYPE, records, strength
from model import whitening
from profiles import control, fwhm, velocity

VMR = dict(H2O=0., CO2=420e-6, CH4=1.9e-6, N2O=335e-9, CO=1e-7, O2=.20946, O3=4e-8)
MASS = dict(H2O=18., CO2=44., CH4=16., N2O=44., CO=28., O2=32., O3=48.)
V = np.arange(-140., 180.1, .5)


def parameters(species, atmosphere, pwv=3., airmass=1.25):
    raw = np.fromfile(f"data/hitran/{species}.par", dtype=DTYPE)
    lines = records(raw[np.isin(raw["iso"], [b"1", b"2", b"3"])])
    water = atmosphere["water_column_per_mm_cm2"] * pwv
    dry = atmosphere["dry_air_column_cm2"] - water*18.01528/28.9644
    column = water if species == "H2O" else dry*VMR[species]
    frac = column/(water+dry)
    t, p = atmosphere["temperature_K"], atmosphere["pressure_bar"]
    lines = lines[lines["int"]*column.sum() > 1e-8]
    s = np.array([strength(lines, temp) for temp in t]) * column[:, None] * airmass
    gamma = gamma_hitran(p[:, None], t[:, None], (p*frac)[:, None], lines.Tdpair.values,
                         lines.airbrd.values, lines.selbrd.values) + gamma_natural(lines.A.values)
    nu = lines.wav.values + (p/Patm)[:, None]*lines.Pshft.values
    sigma = np.asarray(doppler_sigma(nu, t[:, None], MASS[species]))
    return nu, s, sigma, np.asarray(gamma)


def tau(rest, data):
    nu, s, sigma, gamma = data
    grid = 1e4/rest/(1+V/C)
    kept = abs(nu[0]-1e4/rest) < 6.
    result = np.zeros_like(grid)
    for i in range(len(s)):
        v = voigt_profile(grid[:, None]-nu[i, kept], sigma[i, kept], gamma[i, kept])
        result += v @ s[i, kept]
    return result


def column_templates(rest, params):
    opacity = np.stack([tau(rest, data) for data in params])
    transmission = np.exp(-opacity.sum(axis=0))
    blur = fwhm(rest) / (2.35482 * .5)
    trans = gaussian_filter1d(transmission, blur)
    slope = -gaussian_filter1d(opacity*transmission, blur, axis=1) / np.maximum(trans, 1e-8)
    return trans, slope


def main():
    table = pd.read_csv("table4.csv")
    with ZipFile("data/each_epoch_spectra.zip") as z:
        bvc = np.loadtxt(z.open("each_epoch_spectra/BVCs.txt"))
    atmosphere = np.load("data/hitran/standard_atmosphere.npz")
    params = [parameters(name, atmosphere) for name in VMR]
    rows = []
    for item in table.itertuples():
        m, rest = item.order, item.rest_um
        # Derivative of a spectrum divided by a telluric standard with a
        # small relative molecular column error, evaluated after convolution.
        trans, slope = column_templates(rest, params)
        for c in "AB":
            w, y, err, published, good, _, rv = read_order(c, m)
            sigma = np.hypot(err, .016 if c == "A" else .014)
            keep = good & (w > w[0]+.001) & (w < w[-1]-.001)
            for center in table.rest_um:
                keep &= abs(velocity(w, center, rv)) > 100
            ref, _ = control(w, y, sigma, published, keep)
            whiten, _ = whitening(y-ref, sigma, keep)
            core = good & (abs(velocity(w, rest, rv)) <= 50)
            if core.sum() < 8:
                continue
            v = C * (w[core, None]/rest/(1+bvc/C)-1)
            t = np.interp(v, V, trans)
            response = np.zeros((len(w), len(params)))
            response[core] = ref[core, None]*np.stack(
                [np.interp(v, V, g).mean(1) for g in slope], axis=1)
            transform = whiten(core)
            r, g = transform(y-ref), transform(response)
            # Allow an arbitrary offset and compare one column error at a time.
            offset = transform(np.ones_like(w))
            g -= np.outer(offset, offset@g)/(offset@offset)
            q = (g*g).sum(0)
            amp = np.clip((r@g)/np.maximum(q, 1e-15), -.2, .2)
            gains = 2*amp*(r@g) - amp**2*q
            j = gains.argmax()
            rows.append(dict(order=m, target=rest, component=c, min_trans=t.mean(1).min(),
                             lowest_epoch=t.min(), max_effect=.2*np.max(abs(response)),
                             species=list(VMR)[j], fraction=amp[j], gain=gains[j]))
    pd.DataFrame(rows).to_csv("telluric.csv", index=False, float_format="%.8g")


if __name__ == "__main__":
    main()
