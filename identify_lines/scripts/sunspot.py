"""Check for absorption at candidate positions in the NSO spot5 FTS atlas."""

from pathlib import Path

import numpy as np
import pandas as pd

from anchors import groups, predict
from catalog import BASE, partition, strengths, water
from check_atlas import C

V = np.arange(-12., 12.01, .5)


def atlas(i):
    # The fixed-width NaN sentinel touches the last digit of the wavenumber.
    record = "S9,S13,S13,S"+str(14 if i == 1 else 1)
    x = np.fromfile(f"data/sptr{i}ascii", dtype=record)
    nu, flux, transmission = (x[k].astype(float) for k in ("f0", "f1", "f2"))
    assert np.all(np.diff(nu) > 0.)
    valid = (transmission > .80) & (transmission < 1.1) & (flux > .3) & (flux < 1.4)
    return nu, flux, valid


def profiles(data, nu, offsets):
    x, flux, valid = data
    wave = np.asarray(nu)[:, None]*(1.+offsets[None, :]/C)
    good = np.interp(wave, x, valid.astype(float), left=0., right=0.).min(1) == 1.
    return np.where(good[:, None], np.interp(wave, x, flux), np.nan)


def catalogue():
    _, tests = groups()
    wanted = {s[1] for s in tests}
    controls, targets = [], []
    for p in sorted(Path("data").glob("water??.npz")):
        d = water(int(p.stem[-2:]), 1.e-25)
        d["hot"] = strengths(3200., d.A.values, d.g.values, d.nu.values, d.el.values,
                             partition(BASE))
        known = d[(d.degree >= 8) & (d.error < .003) & (d.el > 1800.) & (d.hot > 1.e-23)]
        controls.extend(known.nu+known.du-known.dl)
        targets.append(d[d.u.isin(wanted)])
    d = pd.concat(targets)
    rows = []
    for site, (upper, lower_kind) in tests.items():
        rest, u = site[:2]
        l = site[1+len(upper)]
        line = d[(d.u == u) & (d.l == l)]
        if line.empty:
            continue
        r, = line.itertuples()
        name, changes = list(predict(site))[-1]
        if lower_kind == "UCL":
            name, changes = next(predict(site))
        updated = r.nu+changes[u]-changes[l]
        if abs(updated-r.nu) >= .05:
            rows.append(dict(target=rest, u=u, l=l, prediction=name, original=r.nu,
                             proposed=updated, S3200=r.hot))
    stars = pd.DataFrame(rows).drop_duplicates(["u", "l"])
    controls = np.array(controls)
    for nu in stars.original:
        controls = controls[abs(C*(controls/nu-1.)) > 100.]
    # Combine unresolved control doublets into one location.
    controls = np.sort(controls)
    return stars, controls[np.r_[True, np.diff(controls)/controls[1:]*C > 6.]]


def run():
    stars, controls = catalogue()
    calibration, results = [], []
    for i in range(1, 5):
        data = atlas(i)
        for band, lower, upper in [("K", 4000, 5300), ("H", 5500, 6800)]:
            ctrl = controls[(controls > lower) & (controls < upper)]
            stack = profiles(data, ctrl, V)
            ok = np.isfinite(stack).all(axis=1)
            assert ok.sum() >= 100
            def align(a):
                profile = np.median(a, axis=0)
                return V[profile.argmin()]
            shift = align(stack[ok])
            # Report odd and even water controls and restrict use to agreement.
            odd, even = align(stack[ok][::2]), align(stack[ok][1::2])
            calibration.append(dict(spectrum=i, band=band, controls=ok.sum(), shift=shift,
                                    odd=odd, even=even, contrast=np.ptp(np.median(stack[ok], axis=0))))
            selected = stars[stars.original.between(lower, upper)].copy()
            q = np.column_stack([np.ones_like(V), V, -np.exp(-.5*(V/2.)**2)])
            for label in ["original", "proposed"]:
                p = profiles(data, selected[label], V+shift)
                selected[label+"_depth"] = p@np.linalg.pinv(q)[2]
            results.append(selected.assign(spectrum=i, consistent=abs(odd-even) <= 1.))
    pd.DataFrame(calibration).to_csv("spot_cal.csv", index=False, float_format="%.9g")
    pd.concat(results).to_csv("spot_check.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    run()
