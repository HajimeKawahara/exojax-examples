"""Finite-pixel photon response, including spot denominators and calibration tangents."""
from pathlib import Path
import sys

from astropy.io import fits
import jax
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
from exojax.utils.constants import c
from exojax.utils.grids import wavenumber_grid
from exojax.database import CdbCIA
from exojax.opacity import OpaCIA, OpaRayleigh
from methods.photon_weighted_response.photon_response import response

from opacity_store import request, validate, fingerprint
from system import RV, SYSTEMIC
from trial import WORK, OUT, read, save, digest

SPOTS = np.array([3300, 3700, 4000, 4300, 4600])
CIA = Path("work/w39/inputs")
DEPTH = {"G": "depthG11", "S": "depthS1", "M": "depthM1"}


def grid_info(job):
    path = WORK / job / "lines"
    grid = read(path / "grid.json")
    opacity = read(path / "opacity.json")
    validate(opacity["recipe"], grid)
    if (digest(path/"grid.json") != opacity["grid_sha256"] or
            fingerprint(request(opacity["recipe"], grid)) != opacity["key"]):
        raise ValueError("Opacity metadata changed")
    return grid


def stellar(nu):
    path = WORK / "star1"
    for key, row in read(path / "sources.json").items():
        if digest(path / (key+".fits")) != row["sha256"]:
            raise ValueError("Changed photosphere or spot template")
    rest = fits.getdata(path / "wave.fits")*1.e-4
    # The incident grid is in the planet frame. Shift the star into that frame.
    w = 1.e4/nu*np.exp((RV-SYSTEMIC)/c)
    spectra = []
    for t in [4800, *SPOTS]:
        y = np.interp(w, rest, fits.getdata(path / f"{t}.fits")*rest**2)
        if w.max() > 5.4:
            anchor = (w >= 5.1) & (w <= 5.4)
            bb = w**-3/np.expm1(14387.77/(w*t))
            y[w > 5.4] = bb[w > 5.4]*np.median(y[anchor]/bb[anchor])
        spectra.append(y)
    phot = spectra[0]
    return phot/phot.mean(), np.asarray(spectra[1:])/phot


def continuum(nu, temperatures):
    ray = np.zeros(len(nu))
    cia = np.zeros((len(temperatures), len(nu)))
    for gas, ratio in [("H2", .85), ("He", .15)]:
        ray += ratio*np.asarray(OpaRayleigh(nu, gas).xsvector())
        db = CdbCIA(str(CIA / f"H2-{gas}_2011.cia"), nu[[0,-1]])
        op = OpaCIA(db, nu)
        inside = (nu >= float(db.nucia[0])) & (nu <= float(db.nucia[-1]))
        for i, t in enumerate(temperatures):
            cia[i, inside] += .85*ratio*10.**np.asarray(op.logacia_vector(float(t)))[inside]
    return ray, cia


def instrument(w, width, band):
    if band == "G":
        table = fits.getdata(WORK / "disp.fits")
        r = np.interp(w, table["WAVELENGTH"], table["R"])
    elif band == "S":
        r = np.full_like(w, 700.)
    else:
        r = np.minimum(160., 40.+24.*(w-5.))
    half = .5*width/w
    lower, upper = c*np.log1p(-half), c*np.log1p(half)
    inside = (c/(2.354820045*r))**2 - (upper-lower)**2/12.
    if inside.min() <= 0:
        raise ValueError("Pixel variance exceeds the design LSF")
    # Velocity changes by about 17 km/s from ingress to egress.
    total = inside + 5.**2
    return lower, upper, np.sqrt(total), inside/total


def finite(nu, data, band, verify=True):
    """Gaussian integral in log wavelength, constant within-pixel throughput."""
    w, width = data["wave"], data["width"]
    light, colors = stellar(nu)
    lo, hi, sigma, frac = instrument(w, width, band)
    center = (1.e4/w)*np.exp(RV/c)
    start = np.searchsorted(nu, center*np.exp((-hi-7.*sigma)/c))-1
    stop = np.searchsorted(nu, center*np.exp((-lo+7.*sigma)/c))+1
    n = int((stop-start).max())
    if start.min() < 0 or stop.max() > len(nu):
        raise ValueError("Insufficient line coverage")
    start = np.minimum(start, len(nu)-n)
    weights = np.empty((3, len(w), n), np.float32)
    ratios = np.empty((3, len(SPOTS), len(w)))
    errors = []
    for j in range(0, len(w), 32):
        rows = slice(j, j+32)
        ix = start[rows, None]+np.arange(n)
        x = c*np.log(nu[ix]/center[rows, None])
        a = (x+lo[rows, None])/sigma[rows, None]
        b = (x+hi[rows, None])/sigma[rows, None]
        ka, kb = np.exp(-.5*a*a)/np.sqrt(2.*np.pi), np.exp(-.5*b*b)/np.sqrt(2.*np.pi)
        kernel = ndtr(b)-ndtr(a)
        dv = (hi-lo)[rows, None]
        # Derivatives at a +0.2 pixel shift and +0.1 log instrumental width.
        ds = .2*dv*(kb-ka)/sigma[rows, None]
        dl = .1*frac[rows, None]*(a*ka-b*kb)
        block = np.stack((kernel, ds, dl))*light[ix]
        block /= block[0].sum(axis=1)[:, None]
        block[1:] -= block[0]*block[1:].sum(axis=2, keepdims=True)
        weights[:, rows] = block
        ratios[:, :, rows] = np.einsum("kij,tij->kti", block, colors[:, ix])
    if verify:
        x, q = leggauss(16)
        for i in np.unique(np.linspace(0, len(w)-1, 9, dtype=int)):
            targets = 1.e4/w[i]*np.exp(-(.5*(hi[i]+lo[i])+.5*(hi[i]-lo[i])*x)/c)
            v = response(nu, targets[None], q, sigma[i:i+1], [RV], [1.],
                         light[None], extent=6., batch=1)
            sl = slice(v.start[0]-start[i], v.start[0]-start[i]+v.weights.shape[1])
            ref = weights[0, i, sl]
            errors.append(float(abs(v.weights[0]-ref).sum()+abs(ref.astype(float).sum()-1.)))
        if max(errors) > 1.e-5:
            raise ValueError(f"ExoDepot mismatch {errors}")
    if (np.max(abs(weights.sum(axis=2, dtype=float)-np.array([[1.], [0.], [0.]]))) > 1.e-6
            or not np.all(np.isfinite(ratios))):
        raise ValueError("Invalid photometry")
    return dict(start=start, weights=weights, ratios=ratios, sigma=sigma), errors


def main(line_job):
    grid = grid_info(line_job)
    band = grid["band"]
    path = WORK / DEPTH[band]
    if digest(path / "depth.npz") != read(path / "checks.json")["sha256"]:
        raise ValueError("Unverified training support")
    nu, _, _ = wavenumber_grid(*grid["bounds"], grid["size"], xsmode="premodit")
    with np.load(path / "depth.npz") as data:
        optics, errors = finite(nu, data, band)
    ray, cia = continuum(nu, grid["temps"])
    if not np.all(np.isfinite(cia)) or not np.all(np.isfinite(ray)):
        raise ValueError("Invalid continuum")
    f = OUT / "optics.npz"
    np.savez(f, nu=nu, ray=ray, cia=cia, **optics)
    info = dict(sha256=digest(f), band=band, lines=line_job, depths=DEPTH[band],
                star_rv=SYSTEMIC, planet_rv=RV, L1_max=max(errors), shape=optics["weights"].shape,
                backend=jax.default_backend(), sigma_kms=np.quantile(optics["sigma"], [0., 1.]).tolist())
    print(info)
    save(OUT / "response.json", info)


if __name__ == "__main__":
    main(sys.argv[1])
