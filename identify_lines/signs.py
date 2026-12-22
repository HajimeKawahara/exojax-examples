"""Audit Table 4 signs in the original coadds and the 93 constituent exposures."""

from zipfile import ZipFile

import numpy as np
import pandas as pd

from check_atlas import C, DATA, read_order
from epochs import exposures, residuals
from profiles import control, velocity


def average(values):
    values = values[np.isfinite(values)]
    return values.mean() if len(values) else np.nan


def audit(c, m, targets, spectra, bvc, night, single, centers):
    w, y, err, f, good, _, rv = read_order(c, m)
    _, _, r, _ = residuals(spectra, c, m, centers)
    keep = good & (w > w[0]+.001) & (w < w[-1]-.001)
    for center in centers:
        keep &= abs(velocity(w, center, rv)) > 100
    ref, _ = control(w, y, np.hypot(err, .016 if c == "A" else .014), f, keep)
    for t in targets.itertuples():
        v = velocity(w, t.rest_um, rv)
        core = good & (abs(v) < 6)
        row = dict(component=c, order=m, target=t.rest_um, shape=t.shape,
                   pixels=core.sum(), raw=average((y-f)[core]),
                   calibrated=average((y-ref)[core]),
                   zero_rv=average((y-f)[good & (abs(v+rv) < 6)]))
        valid = np.isfinite(r[:, core]).sum(axis=1) >= 2
        row["epochs"] = valid.sum()
        if valid.any():
            series = np.nanmean(r[valid][:, core], axis=1)
            row["positive"] = (series > 0).sum()
            for label, group in zip(["low", "mid", "high"], np.array_split(np.argsort(bvc), 3)):
                member = np.isin(np.flatnonzero(valid), group)
                row[label] = average(np.array([average(series[member & (night[valid] == n)])
                                               for n in np.unique(night[group])]))
        # Figure 6/7 single-species spectra are for the global model. Their
        # central depressions relative to the local maximum are indicative only.
        x = C * (single[:, 0]/(t.rest_um*(1+rv/C)) - 1)
        if (abs(x) < 6).any():
            depth = 1 - single[abs(x) < 6, 1:].mean(0)/single[abs(x) < 150, 1:].max(0)
            row.update(zip("h2o ch4 co nh3 feh h2 h2s".split(), depth))
        yield row


if __name__ == "__main__":
    table = pd.read_csv("table4.csv")
    single = {c: np.loadtxt(next(DATA.glob(f"fig{i}_panel_b*"))) for c, i in zip("AB", [6, 7])}
    rows = []
    with ZipFile(DATA/"each_epoch_spectra.zip") as archive:
        for m, targets in table.groupby("order"):
            args = exposures(archive, m)
            for c in "AB":
                rows.extend(audit(c, m, targets, *args, single[c], table.rest_um))
    pd.DataFrame(rows).to_csv("signs.csv", index=False, float_format="%.8g")
