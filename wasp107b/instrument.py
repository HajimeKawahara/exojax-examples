"""Calibrate a column-integrated G395H response using only out-of-transit flux."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import least_squares
from scipy.special import ndtr

from trial import digest

DISPERSION = "../transmission/wasp39b/data/jwst_nirspec_g395h_disp.fits"
DB = Path("work/db")


def star(temp=4400):
    wav = fits.getdata(next(DB.glob("WAVE*.fits")))/10000.
    fl = fits.getdata(next(DB.glob(f"lte0{temp}*.fits")))
    ok = (wav >= 2.54) & (wav <= 5.48)
    return wav[ok], np.asarray(fl[ok], float)*wav[ok]**2  # proportional to F_nu


def table(wave):
    t = fits.getdata(DISPERSION)
    return np.interp(wave, t["WAVELENGTH"], t["R"])


def response(dx, width, sigma):
    # Integral over a detector column of the pre-sampling Gaussian.
    return ndtr((dx+width*.5)/sigma) - ndtr((dx-width*.5)/sigma)


def sigma(wave, dl, fwhm):
    # fwhm refers to a Gaussian with the second moment of the combined LSF.
    return np.sqrt(np.maximum((fwhm/2.35482)**2 - dl**2/12, (.12*dl)**2))


def stellar_data(filename, geometry, d):
    assert digest(filename) == Path(filename).name
    use = geometry["d"] == d
    col = geometry["col"][use]
    wave = geometry["wave"][use]
    with fits.open(filename) as h:
        t = h["TIME"].data["time_bmjd_tdb"]
        np.testing.assert_allclose(h["WAVELENGTH"].data[col], wave, atol=1.e-8)
        good = (np.abs(t-60118.448872) > .075) & (np.arange(len(t))>=3)
        flux = np.array(h["FLUX"].data[good][:, col], dtype=float)
        flux[np.asarray(h["ANALYST_MASK"].data[good][:,col], bool)] = np.nan
    return np.nanmedian(flux, axis=0), np.nanmedian(flux[::2],axis=0), np.nanmedian(flux[1::2],axis=0)


def calibrate(wave, width, obs, model, sel=None):
    if sel is None:
        sel = np.ones(len(wave), bool)
    level = median_filter(obs, size=31)
    positive = np.isfinite(obs) & (obs > 0)
    sel = sel & positive
    obs = np.where(positive, obs, level)
    x = np.arange(-8., 8.01, .048)
    f = np.interp(wave[:, None]+width[:, None]*x, *model)
    nominal = wave / table(wave) / width

    def high(y):
        return y/gaussian_filter1d(y, 12)-1

    y = high(obs)

    def predict(p):
        shift, scale, contrast = p
        s = sigma(wave, 1., nominal*scale)
        a = response(x+shift, 1., s[:, None])
        return contrast*high(np.einsum("ij,ij->i", f, a)/a.sum(axis=1))

    def resid(p):
        return (predict(p)-y)[sel]

    best = least_squares(resid, [0., 1., 1.], loss="soft_l1", f_scale=.004,
                          bounds=([-3., .6, .1], [3., 1.7, 2.]))
    r = resid(best.x)
    scatter = 1.4826*np.median(abs(r-np.median(r)))
    return dict(parameters=best.x.tolist(), rms=float(np.std(r)), robust_rms=scatter,
                contrast_free_rms=float(np.std(resid([*best.x[:2], 1.]))),
                raw_rms=float(np.std(y[sel])), count=int(sel.sum())), y, predict(best.x)


if __name__ == "__main__":
    g = dict(np.load("work/split/train.npz"))
    dest = Path(sys.argv[1])
    report, arrays = {}, {}
    for d, filename in enumerate(sys.argv[2:]):
        use = g["d"] == d
        w, wid = g["wave"][use], (g["hi"]-g["lo"])[use]
        obs, odd, even = stellar_data(filename, g, d)
        ref = star()
        full, y, fit = calibrate(w, wid, obs, ref)
        print(d, full, flush=True)
        alt = {"odd": (odd, ref, None), "even": (even, ref, None),
               "hot": (obs, star(4500), None), "cool": (obs, star(4000), None),
               "outside": (obs, ref, ~g["eligible"][use])}
        for k, indices in enumerate(np.array_split(np.arange(len(w)), 4)):
            alt["quarter_"+str(k)] = (obs, ref, np.isin(np.arange(len(w)), indices))
        fits_all = {k: calibrate(w,wid,*v)[0] for k,v in alt.items()}
        report["NRS"+str(d+1)] = dict(full=full, nonpositive=g["col"][use][obs<=0].tolist(), **fits_all)
        arrays["NRS"+str(d+1)] = np.array([w, obs, y, fit])
    np.savez(dest/"stellar.npz", **arrays)
    (dest/"response.json").write_text(json.dumps(report,indent=2)+"\n")
    Path(os.environ["MCEG_RESULT"]).write_text(json.dumps(dict(
        summary="Stellar line fits complete on out-of-transit flux. Check quarter-to-quarter stability.",
        metrics={k+"_"+key: dict(value=v["full"]["parameters"][i], unit=unit)
                 for k,v in report.items() for i,(key,unit) in enumerate([("shift","pixel"),("width","ratio")])})))
