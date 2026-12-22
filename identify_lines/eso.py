"""Transfer protected IGRINS windows to single-extraction CRIRES+ spectra."""

from pathlib import Path

import numpy as np
import pandas as pd
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.utils import iers
from scipy.ndimage import gaussian_filter1d, minimum_filter1d, percentile_filter
from scipy.optimize import least_squares

from check_atlas import C, read_order
from profiles import control, fwhm, velocity

iers.conf.auto_download = False


def exposure(path):
    with fits.open(path) as hdus:
        assert all(h.verify_checksum() == h.verify_datasum() == 1 for h in hdus)
        h = hdus[0].header
        assert h["SPECSYS"] == "TOPOCENT" and h["PROG_ID"] == "110.23RW.002"
        site = EarthLocation.from_geodetic(*(h["ESO TEL " + k] for k in
                                            ("GEOLON", "GEOLAT", "GEOELEV")))
        mid = Time((h["MJD-OBS"]+h["MJD-END"])/2, format="mjd")
        bvc = SkyCoord(h["RA"], h["DEC"], unit="deg").radial_velocity_correction(
            obstime=mid, location=site).to_value("km/s")
        airmass = (h["ESO TEL AIRM START"] + h["ESO TEL AIRM END"])/2
        rec = hdus[1].data[0]
        chips = {}
        for j in range(0, len(rec["WAVE"]), 2048):
            w, y, e, q = [rec[k][j:j+2048].astype(float)
                          for k in ("WAVE", "FLUX", "ERR", "QUAL")]
            assert np.all(np.diff(w) > 0)
            valid = (q == 0) & np.isfinite(y) & np.isfinite(e) & (e > 0)
            chips[rec["ORDER"][j], rec["DETEC"][j]] = (
                C*np.log(w/1000), np.where(valid, y/np.nanmedian(y[valid]), np.nan))
        return dict(chips=chips, bvc=bvc, science="Luhman" in h["OBJECT"],
                    night=int(mid.mjd), id=path.stem[-3:], power=h["SPEC_RES"],
                    airmass=airmass, mjd=mid.mjd)


def smooth(exp, chip, grid, width):
    v, y = exp["chips"][chip]
    z = np.interp(grid, v, y, left=np.nan, right=np.nan)
    # Uniform 1 km/s grid. Require local data in both spectra.
    sigma = np.sqrt(width**2-(C/exp["power"])**2)/2.35482
    w = gaussian_filter1d(np.isfinite(z).astype(float), sigma, mode="constant")
    flux = gaussian_filter1d(np.nan_to_num(z), sigma, mode="constant")
    return np.where(w > .95, flux/w.clip(.01), np.nan)


def atlas(c, m, centers):
    w, y, err, model, ok, _, rv = read_order(c, m)
    mask = ok & (w > w[0]+.001) & (w < w[-1]-.001)
    for center in centers:
        mask &= abs(velocity(w, center, rv)) > 100
    ref, _ = control(w, y, np.hypot(err, .016 if c == "A" else .014), model, mask)
    v = C*np.log(w/(1+rv/C))
    observed = np.where(ok, y, np.nan)
    if m == 77:
        # Only ~20 off-target samples on chip 31. Use m76 controls on
        # this chip via the short overlap. This transfer is approximate.
        u, other, model2, _ = atlas(c, 76, centers)
        ix = v > u[0]
        scale = np.nanmedian(observed[ix]/np.interp(v[ix], u, other))
        assert .8 < scale < 1.2
        take = u > v[-1]
        v = np.r_[v, u[take]]
        observed = np.r_[observed, scale*other[take]]
        ref = np.r_[ref, scale*model2[take]]
    return v, observed, ref, rv


def calibrate(sci, std, chip, m, a, b, centers, width=None):
    v, _ = sci["chips"][chip]
    x = np.arange(v[0], v[-1], 1.)
    width = width or fwhm(np.exp(x.mean()/C))
    y, s = [smooth(e, chip, x, width) for e in (sci, std)]
    envelope = gaussian_filter1d(percentile_filter(np.nan_to_num(s), 95, 301), 60.)
    tr = s/envelope.clip(.1)
    base = x + sci["bvc"]
    keep = np.isfinite(y) & (tr > .65) & (s > .3)
    # Good for any shift in the search interval, including around masked holes.
    keep &= minimum_filter1d((tr > .5).astype(int), 7, mode="constant").astype(bool)
    mask = keep.copy()
    for u, flux, _, rv in (a, b):
        valid = np.isfinite(np.interp(base-rv, u, flux, left=np.nan, right=np.nan))
        mask &= minimum_filter1d(valid.astype(int), 15, mode="constant").astype(bool)
    for t in centers:
        mask &= abs(base-C*np.log(t)-19) > 105
    mask &= abs(x-C*np.log(2.16612)) > 600  # Br gamma in the standard
    if mask.sum() < 75:
        return
    z = (x-x[mask].mean())/max(np.ptp(x[mask]), 500)
    ratio = sci["airmass"]/std["airmass"]

    def evaluate(p):
        scale, slope, curve, mix, shift, split, sky, power, contrast = p
        u = base-a[3]-shift+split/2
        w = base-b[3]-shift-split/2
        star = np.interp(x-sky, x, s)
        factor = np.exp(scale+slope*z+curve*z*z)*star*(star/envelope.clip(.1)).clip(.1)**(power-1)
        def blend(k):
            return (mix*np.interp(u, a[0], a[k], left=np.nan, right=np.nan)
                    + (1-mix)*np.interp(w, b[0], b[k], left=np.nan, right=np.nan))
        return 1+(y/factor-1)/contrast, blend(1), blend(2), u, w

    def objective(p):
        obs, pred, *_ = evaluate(p)
        return np.r_[p[8]*(obs[mask]-pred[mask])/.015, p[1]/.10, p[2]/.10,
                     p[4]/3, p[5]/1.5, p[6], (p[7]-ratio)/.20, (p[8]-1)/.4]

    fit = least_squares(objective, [0., 0., 0., .5, 0., 0., 0., ratio, .8], loss="soft_l1",
                        bounds=([-2,-.5,-.5,0,-5,-3,-2,.4,.25],[2,.5,.5,1,5,3,2,1.6,1.75]))
    assert fit.success
    obs, ig, ref, u, w = evaluate(fit.x)
    mix = fit.x[3]
    common = dict(night=sci["night"], science=sci["id"], standard=std["id"],
                  chip=10*chip[0]+chip[1], order=m)
    rms = np.sqrt(np.mean((obs[mask]-ig[mask])**2))
    params = dict(**common, bvc=sci["bvc"], controls=mask.sum(), rms=rms,
                  **dict(zip("scale slope curve mix shift split sky exponent contrast".split(),fit.x)))
    return params, common, obs, ig, ref, u, w, tr, keep, mask


def transfer(sci, std, chip, m, sites, predictions, centers, out):
    a, b = [atlas(c, m, centers) for c in "AB"]
    fit = calibrate(sci, std, chip, m, a, b, centers)
    if fit is None:
        return
    params, common, obs, ig, ref, u, w, tr, keep, _ = fit
    out[0].append(params)
    mix = params["mix"]
    for t in sites:
        diff = predictions[(predictions.order == m) & (predictions.target == t)]
        va, vb = u-C*np.log(t), w-C*np.log(t)
        vc = mix*va+(1-mix)*vb
        core = (abs(vc) <= 50) & keep & np.isfinite(ref+obs)
        if not core.any():
            continue
        for name in (["endpoints", "link642"] if diff.link642.notna().any() else ["endpoints"]):
            change = np.zeros_like(u) if len(diff) else np.full_like(u, np.nan)
            for c, vel, weight in [("A", va, mix), ("B", vb, 1-mix)]:
                part = diff[diff.component == c]
                if len(part):
                    assert np.all(np.diff(part.v) > 0)
                    shift = np.interp(vel, part.v, part[name], left=np.nan, right=np.nan)
                    gap = np.diff(part.v)
                    for left, right in zip(part.v.values[:-1][gap>4], part.v.values[1:][gap>4]):
                        shift[(vel > left) & (vel < right)] = np.nan
                    change += weight*shift
            residual = obs-ref
            sample = dict(**common, target=t, prediction=name)
            out[2].append(pd.DataFrame(dict(**sample,v=vc[core],standard_flux=tr[core],
                                            eso=residual[core],igrins=(ig-ref)[core],
                                            response=change[core])))
            for threshold in (.65,.85):
                use = core & (tr >= threshold)
                center = use & (abs(vc) <= 6)
                score = use & np.isfinite(change)
                overlap = use & np.isfinite(ig)
                row = dict(**sample, cut=threshold,n=use.sum(),central=center.sum(),
                           scored=score.sum(),both=overlap.sum())
                if center.any():
                    row["center_eso"] = residual[center].mean()
                    at = center & overlap
                    if at.any():
                        row["center_ig"] = (ig-ref)[at].mean()
                for label, select, pred in [("fixed",score,change),("empirical",overlap,ig-ref)]:
                    if select.sum() >= 15:
                        d = residual[select]
                        r = pred[select]
                        row[label+"_rms"] = np.sqrt(np.mean(d*d))-np.sqrt(np.mean((d-r)**2))
                        row[label+"_ratio"] = d@r/(r@r)
                        slope = np.column_stack([np.ones(len(d)),vc[select]])
                        def detrend(arr):
                            return arr - slope @ np.linalg.lstsq(slope,arr,rcond=None)[0]
                        row[label+"_shape"] = np.std(detrend(d))-np.std(detrend(d-r))
                out[1].append(row)


if __name__ == "__main__":
    data = [exposure(p) for p in sorted(Path("data").glob("ADP*.fits"))]
    pred = pd.concat(pd.read_csv(f"mceg/evidence/pin{k}_samples.csv")
                     for k in ("K","Link","More","Spin","New"))
    table = pd.read_csv("table4.csv").rename(columns={"rest_um":"target"})
    sites = pd.concat([table, pred, pd.DataFrame({"order":[75,82],"target":[1e4/4230.755746,2.18466]})])
    centers = sites.target.unique()
    out = [], [], []
    for sci in data:
        if not sci["science"]:
            continue
        for std in data:
            if std["science"] or std["night"] != sci["night"]:
                continue
            for key, (v, _) in sci["chips"].items():
                matches = sites[(C*np.log(sites.target)).between(v[0]-5,v[-1]+5)]
                for m,g in matches.groupby("order"):
                    transfer(sci,std,key,m,g.target.unique(),pred,centers,out)
    for key, frame in zip(("fits","scores","samples"), [pd.DataFrame(out[0]),
                          pd.DataFrame(out[1]),pd.concat(out[2])]):
        frame.to_csv(f"crplus_{key}.csv",index=False,float_format="%.9g")
        print(key,len(frame))
