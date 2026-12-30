"""Expose only primary binned G395H radii and the two auxiliary spectra."""
import os
from pathlib import Path

import h5py
import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter

from measure import DATA, BASE, SCALE, bins, radius
from run import digest


def prepare(out):
    disp = fits.getdata(DATA/"jwst_nirspec_g395h_disp.fits", 1)
    w = np.load(DATA/"wavelength.npy") / 1000.
    sigma = SCALE * np.load(DATA/"wasp39b_nirspec_g395h_rp_std.npy")
    p = DATA/"wasp39b_nirspec_g395h_rp_mean.npy"
    split = 1 + np.argmax(np.diff(w))
    det = (np.arange(len(w)) >= split).astype(int)
    j, a = bins(w, sigma, det)
    y = a @ radius(np.load(p))
    assert np.all(np.diff(w) > 0) and np.all(sigma > 0)
    assert len(y) == 178 and np.isfinite(y).all() and not np.any(a.sum(0) <= 0)
    g = dict(wG=w, eG=sigma, det=det, j=j, B=a, yB=y, eB=np.sqrt((a*a) @ sigma**2),
             dG=np.interp(w, disp["WAVELENGTH"], disp["DLDS"]),
             rG=np.interp(w, disp["WAVELENGTH"], disp["R"]), source=digest(p))
    s, rp, lo, hi = np.loadtxt(DATA/"niriss_order1.txt").T
    s /= 1000.
    order = dict(wS=s, dS=median_filter(np.gradient(s), 7), yS=radius(rp),
                 eS=SCALE*(lo+hi)/2, rS=np.full(len(s), 700.))
    with h5py.File(DATA/"miri.h5") as f:
        m = f["wavelength"][:]
        lrs = dict(wM=m, dM=2*f["wavelength_error"][:], yM=f["dppm"][:]-BASE,
                   eM=f["dppm_error"][:], rM=np.minimum(160., 40.+24.*(m-5.)))
    data = {**g, **order, **lrs}
    for band in "BSM":
        assert np.isfinite(data["y"+band]).all() and (data["e"+band] > 0).all()
        print(band, len(data["y"+band]), np.median(data["y"+band]), np.median(data["e"+band]))
    np.savez(out/"training.npz", **data)


if __name__ == "__main__":
    prepare(Path(os.environ["W39_JOB"]))
