"""Construct one independent light-curve matrix per detector."""
from pathlib import Path
import sys
import warnings

from astropy.io import fits
import numpy as np
from scipy.ndimage import median_filter

from acquire import catalog
from intake import VISITS
from system import center
from trial import WORK, OUT, digest, read, save


def train(role):
    rows = catalog(role)
    root = WORK / f"input{role}a"
    pins = read(root / "files.json")
    for row in rows:
        name = row["filename"]
        path = root / name
        if path.is_symlink() or path.stat().st_mode & 0o222 or digest(path) != pins[name]:
            raise ValueError("Unverified exposure")
    return rows, root


def assemble(segments, detector, count):
    """Take only time-resolved extractions from one validated visit."""
    stacks = []
    meta = []
    for h in segments:
        head = h[0].header
        t = h["INT_TIMES"].data
        parts = [u for u in h if u.name == "EXTRACT1D" and
                 (detector != "nis" or u.header.get("SPORDER") == 1)]
        if len(parts) != 1 or head["DETECTOR"].lower() != detector or head["NINTS"] != count:
            raise ValueError("Ambiguous detector, order or time sequence")
        a = parts[0].data
        idx = a["INT_NUM"]
        if not np.array_equal(idx, t["integration_number"]):
            raise ValueError("Invalid integration index")
        stamp = t["int_mid_BJD_TDB"]
        np.testing.assert_allclose(stamp, a["TDB-MID"], atol=1.e-8, rtol=0.)
        valid = ((a["DQ"] & 1) == 0) & np.isfinite(a["FLUX"]) & (a["FLUX_ERROR"] > 0)
        valid &= np.isfinite(a["FLUX_ERROR"]) & np.isfinite(a["WAVELENGTH"])
        stacks.append([np.array(x) for x in (idx, stamp, a["WAVELENGTH"], a["FLUX"],
                                              a["FLUX_ERROR"], valid)])
        meta.append({k: head[k] for k in head if k.startswith(("R_", "S_")) or
                     k in ("VISIT_ID", "EFFINTTM", "CAL_VER", "CRDS_CTX", "SUBARRAY")})
    idx, stamp, wave, flux, error, ok = (np.concatenate(x) for x in zip(*stacks, strict=True))
    if not np.array_equal(idx, np.arange(1, count+1)) or not np.all(np.diff(stamp) > 0):
        raise ValueError("Incomplete detector")
    if not np.all(np.isfinite(stamp)):
        raise ValueError("Missing detector time")
    return stamp, wave, flux, error, ok, meta


def quality(stamp, wave, flux, error, ok, detector):
    w = np.nanmedian(wave, axis=0)
    edge = np.r_[w[0]-.5*(w[1]-w[0]), .5*(w[1:]+w[:-1]), w[-1]+.5*(w[-1]-w[-2])]
    width = np.abs(np.diff(edge))
    # Retain the dispersion direction in pixel IDs. Never bridge a removed column.
    lo, hi = dict(nrs1=(2.89, 3.71), nrs2=(3.83, 5.15), nis=(.87, 2.80),
                  mirimage=(5.1, 11.8))[detector]
    flux[~ok] = np.nan
    error[~ok] = np.nan
    level = np.nanmedian(flux, axis=0)
    snr = level/np.nanmedian(error, axis=0)
    rel = flux/level - 1.
    noise = 1.4826022/np.sqrt(2.)*np.nanmedian(np.abs(np.diff(rel, axis=0)), axis=0)
    base = median_filter(np.where(np.isfinite(noise), noise, 1.), size=31, mode="nearest")
    reason = (ok.mean(0) < .95).astype(int)
    reason += 2*(~np.isfinite(w+width) | (w < lo) | (w > hi) | (width <= 0))
    reason += 4*(~np.isfinite(snr) | (snr < 20.))
    reason += 8*(~np.isfinite(noise) | (noise <= 0) | (noise > 2.5*base))
    p = np.flatnonzero(reason == 0)
    p = p[np.argsort(w[p])]
    if len(p) < 15 or not np.all(np.abs(np.diff(p)) >= 1) or np.any(np.diff(w[p]) <= 0):
        raise ValueError("Invalid spectral support")
    # Isolated integration outliers in units of the high frequency scatter.
    noise = noise[p]
    y = rel[:, p]
    trend = np.nanmedian(y, axis=1)
    bad = abs(y-trend[:, None]) > 6.*noise
    y[bad] = np.nan
    white = np.nansum(y/noise**2, axis=1)/np.sum(np.isfinite(y)/noise**2, axis=1)
    # First-order spectral drift proxy from the stellar flux gradient, minus white light.
    grad = np.gradient(np.log(level[p]))
    grad -= np.average(grad, weights=noise**-2)
    drift = np.nansum((y-white[:, None])*(grad/noise**2), axis=1)/np.sum((grad/noise)**2)
    diag = dict(detector=detector, n=len(p), total=len(w), interval=w[p[[0, -1]]].tolist(),
                gaps=int(np.sum(np.abs(np.diff(p)) > 1)), jitter_wavelength_pixels=float(
                    np.nanmax(abs(wave[:, p]-w[p])/width[p])),
                cadence_sec=float(np.median(np.diff(stamp))*86400.),
                max_gap_sec=float(np.max(np.diff(stamp))*86400.), mid_ephemeris=center(stamp),
                hours=((stamp[[0,-1]]-center(stamp))*24).tolist(),
                clipped=float(bad.mean()), median_snr=float(np.median(snr[p])),
                median_frac_noise=float(np.median(noise)),
                median_inflation=float(np.median(noise*snr[p])),
                drift_sd=float(np.nanstd(drift)), white_sd_ppm=float(1e6*np.nanstd(np.diff(white))/np.sqrt(2)))
    return dict(stamp=stamp, wave=w[p], pixel=p, width=width[p], noise=noise*1.e6, y=y*1.e6,
                white=white*1.e6, drift=drift, reason=reason, nominal=w), diag


def open_segments(root, rows, det):
    for row in rows:
        if row["detector"].lower() == det:
            with fits.open(root / row["filename"]) as h:
                yield h


def main(role):
    rows, root = train(role)
    summaries = {}
    for detector in VISITS[role][2]:
        segments = open_segments(root, rows, detector)
        raw = assemble(segments, detector, VISITS[role][-1])
        with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
            warnings.filterwarnings("ignore", "All-NaN slice")
            arrays, info = quality(*raw[:-1], detector)
        print(info)
        path = OUT / f"{detector}.npz"
        np.savez(path, **arrays)
        summaries[detector] = dict(info, sha256=digest(path), headers=raw[-1])
        del raw, arrays
    save(OUT / "qc.json", summaries)


if __name__ == "__main__":
    main(sys.argv[1])
