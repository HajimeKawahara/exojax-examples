"""Check IGRINS signs against the separate VLT/CRIRES Luhman observations."""

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from check_atlas import C, read_order
from profiles import control, fwhm, velocity


def check(c, m, targets):
    w, y, err, pub, good, _, rv = read_order(c, m)
    filename = "luhman16a_spectra_detector1" if c == "A" else "luhman16b_spectra"
    spectrum = np.loadtxt("data/"+filename+".csv", skiprows=1, delimiter=",")
    parts = np.split(spectrum, np.flatnonzero(np.diff(spectrum[:, 0]) > .001)+1)
    x, z, _ = min(parts, key=lambda a: abs(a[:, 0].mean()-np.mean(targets))).T
    v = C*np.log(w/(1+rv/C))
    u = C*np.log(x)
    grid = np.arange(u[0], u[-1], .5)
    sigma = np.sqrt(fwhm(x.mean())**2-(C/1e5)**2)/2.35482
    blurred = gaussian_filter1d(np.interp(grid, u, z), sigma/.5)
    start = np.loadtxt("data/parameters.dat")[-4] - (4. if c == "A" else 0.)
    valid = good & (v+start > u[0]+25) & (v+start < u[-1]-25)
    keep = good & (w > w[0]+.001) & (w < w[-1]-.001)
    for t in targets:
        keep &= abs(velocity(w, t, rv)) > 100
    off = valid & keep
    assert off.sum() > 150
    t = np.clip((v+start-grid.mean())/np.ptp(grid), -.5, .5)
    def render(p, data=blurred):
        shift, scale, tilt, offset = p
        return np.interp(v+shift, grid, data)*np.exp(scale+tilt*t)+offset
    def loss(p):
        return np.r_[(render(p)-y)[off]/np.hypot(err[off], .015), p[1:]/[.5, .1, .5]]
    fit = least_squares(loss, [start, 0, 0, 0], loss="soft_l1")
    assert fit.success and abs(fit.x[0]-start) < 10
    aligned = render(fit.x)
    ref, _ = control(w, y, np.hypot(err, .016 if c == "A" else .014), pub, keep)
    independent = np.full(len(w), np.nan)
    if c == "B":
        # The example's own atmospheric fit is available only on B. Keep its
        # detector and line masks and compare on the common resolution grid.
        lam, obs, exo = np.loadtxt("data/luh16B_spectrum_model.dat", unpack=True)
        vel = C*np.log(lam*1e-4)
        ix = np.searchsorted(vel, grid).clip(1, len(vel)-1)
        mask = (vel[ix]-vel[ix-1] < 3) & (grid >= vel[0]) & (grid <= vel[-1])
        delta = gaussian_filter1d(np.interp(grid, vel, obs-exo), sigma/.5)
        independent = render(fit.x, delta)-fit.x[-1]
        independent[render([fit.x[0], 0, 0, 0], gaussian_filter1d(mask*1., sigma/.5)) < .99] = np.nan
    for rest in targets:
        dv = velocity(w, rest, rv)
        core = valid & (abs(dv) <= 50)
        center = valid & (abs(dv) < 6)
        def mean(a):
            use = center & np.isfinite(a)
            return a[use].mean() if use.any() else np.nan
        yield dict(component=c, order=m, target=rest, controls=off.sum(), shift=fit.x[0],
                   scale=np.exp(fit.x[1]), tilt=fit.x[2], offset=fit.x[3],
                   ctrl_rms=np.std((aligned-y)[off]), n=core.sum(), center=center.sum(),
                   igrins=mean(y-ref), crires=mean(aligned-ref), crires_exojax=mean(independent),
                   core_rms=np.std((aligned-y)[core]), ref_rms=np.std((y-ref)[core]))


if __name__ == "__main__":
    table = pd.read_csv("table4.csv")
    result = [row for c, m in [("B", 76), ("B", 77), ("B", 78), ("A", 78)]
              for row in check(c, m, table.loc[table.order == m, "rest_um"].values)]
    pd.DataFrame(result).to_csv("crires.csv", index=False, float_format="%.9g")
