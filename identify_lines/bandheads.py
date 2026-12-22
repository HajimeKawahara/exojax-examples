"""Test a common velocity offset across the CO overtone bandheads."""

import numpy as np
import pandas as pd

from exojax.postproc.spin_rotation import convolve_rigid_rotation
from exojax.utils.information import orthramp

from catalog import CO, carbon_monoxide
from check_atlas import C, read_order
from model import whitening
from profiles import control, fwhm, velocity


def heads():
    lines = carbon_monoxide()
    v = np.loadtxt(CO+".states.bz2", usecols=4, dtype=int)
    for offset, orders in [(2, range(78, 72, -1)), (3, [115, 114, 112, 111, 109])]:
        for low, m in enumerate(orders):
            sub = lines[(v[lines.u-1] == low+offset) & (v[lines.l-1] == low)]
            head = sub.nlargest(1, "nu").iloc[0]
            yield m, low+offset, low, head.nu, head.S


def profile(c, order, rest):
    w, y, err, published, good, rotation, rv = read_order(c, order)
    sigma = np.hypot(err, .016 if c == "A" else .014)
    v = velocity(w, rest, rv)
    keep = good & (w > w[0]+.001) & (w < w[-1]-.001) & (abs(v) > 150)
    for t in pd.read_csv("table4.csv").rest_um:
        keep &= abs(velocity(w, t, rv)) > 100
    ref, _ = control(w, y, sigma, published, keep)
    whiten, _ = whitening(y-ref, sigma, keep)
    dv = np.linspace(-100., 100., 401)
    ip = np.exp(-4*np.log(2)*(dv/fwhm(rest))**2)
    kernel = np.asarray(convolve_rigid_rotation(ip, dv, rotation))
    for offset in (-21., 53.):
        center = good & (abs(v-offset) < 7.)
        core = good & (abs(v-offset) < 45.)
        if center.sum() < 3 or core.sum() < 10:
            continue
        project = whiten(core)
        g = np.interp(v-offset, dv, kernel/kernel.max())
        result = orthramp(project(y-ref), project(np.column_stack([np.ones_like(v), v-offset])),
                          project(g[:, None]), np.ones(core.sum()))
        wave = rest*(1+rv/C)*(1+offset/C)
        yield dict(component=c, offset=offset, center=rest*(1+offset/C), pixels=center.sum(),
                   edge_nm=1000*min(wave-w[0], w[-1]-wave),
                   raw=(y-published)[center].mean(), mean=(y-ref)[center].mean(),
                   amplitude=float(result["amplitude"][0]), gain=float(result["delta_chi2"][0]))


if __name__ == "__main__":
    rows = []
    for order, upper, lower, nu, s in heads():
        for c in "AB":
            for p in profile(c, order, 1.e4/nu):
                rows.append(dict(order=order, upper=upper, lower=lower, head=nu, S=s, **p))
    pd.DataFrame(rows).to_csv("head_check.csv", index=False, float_format="%.9g")
