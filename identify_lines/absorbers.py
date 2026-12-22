"""Screen possible extra absorbers using off-target pixels and a thin-column response."""

import sys

import numpy as np
import pandas as pd

from exojax.database.core.broadening import doppler_sigma, gamma_hitran, gamma_natural
from exojax.database.core.line_strength import line_strength_numpy
from exojax.database.hargreaves.api import MdbHargreaves
from exojax.opacity.initspec import init_modit
from exojax.opacity.modit.modit import xsvector_zeroscan
from exojax.postproc.spin_rotation import convolve_rigid_rotation
from exojax.utils.information import orthramp
from exojax.utils.orthramp_windows import select_orthramp_windows

from check_atlas import C, read_order
from catalog import strengths
from explore import GROUP
from hitran_lines import DTYPE, records, strength
from model import whitening
from profiles import control, fwhm, modes, velocity

# HITRAN molecule, mass (u), generous test scale (ppm by number).
# Minor water intensities already contain terrestrial isotope fractions.
GASES = {11: ("NH3", 17, 100), 13: ("OH", 17, 600), 14: ("HF", 20, .1),
         15: ("HCl", 36, .4), 23: ("HCN", 27, 100), 26: ("C2H2", 26, 200),
         28: ("PH3", 34, .5), 31: ("H2S", 34, 25), 45: ("H2", 2, 850000)}


def catalogues():
    raw = records(np.fromfile("data/candidates.par", dtype=DTYPE))
    assert len(raw) == 147961 and set(raw.id) == set(GASES)
    for key, meta in GASES.items():
        yield *meta, raw[raw.id == key]
    water = np.fromfile("data/hitran/H2O.par", dtype=DTYPE)
    for i, (name, mass) in enumerate([("H218O", 20), ("H217O", 19), ("HDO", 19)], 2):
        yield name, mass, 1000, records(water[water["iso"] == str(i).encode()])
    co2 = np.fromfile("data/hitran/CO2.par", dtype=DTYPE)
    yield "CO2", 44, 500, records(co2[co2["iso"] == b"1"])
    yield "CH4", 16, 500, pd.DataFrame(dict(np.load("data/methane.npz")))


def column(grid, nu, s, width, temp, mass, ppm):
    cont, idx, res, pm = init_modit(nu, grid)
    sigma = doppler_sigma(res, temp, mass)
    ng = np.maximum(width, .0001)*res/nu
    nodes = np.geomspace(ng.min()*.99, ng.max()*1.01, 48)
    xs = np.asarray(xsvector_zeroscan(cont, idx, res, pm, sigma, ng, s, grid, nodes))
    assert np.isfinite(xs).all() and xs.max() > 0
    # Three bars of gas at log g = 5 and mean mass 2.3 u.
    return np.maximum(xs, 0.)*3.e6/(1.e5*2.3*1.66054e-24)*ppm*1.e-6


def iron(grid):
    from pathlib import Path
    from pkgutil import get_data
    assert Path("data/FeH_Hargreaves2010.csv").read_bytes() == get_data(
        "exojax", "data/opacity/FeH_Hargreaves2010.csv")
    base = "data/56Fe-1H__MoLLIST"
    pf = np.loadtxt(base+".pf", unpack=True)
    t = 1300.
    q = np.interp([296., t], *pf)
    df = MdbHargreaves("data/FeH/Hargreaves2010", nurange=[4050., 6900.]).df
    s = line_strength_numpy(t, df.Sij0.values, df.nu_lines.values, df.elower.values, q[1]/q[0])
    yield "FeH_EA", column(grid, df.nu_lines.values, s, .045, t, 57, 1.)
    e, g = np.loadtxt(base+".states.bz2", usecols=[1, 2], unpack=True)
    u, l, a, nu = np.loadtxt(base+".trans.bz2", unpack=True)
    use = (nu >= 4050) & (nu <= 6900)
    s = strengths(t, a[use], g[u[use].astype(int)-1], nu[use], e[l[use].astype(int)-1], pf)
    yield "FeH_FX", column(grid, nu[use], s, .045, t, 57, 1.)


def library():
    temp = 1300.
    grid = np.geomspace(4049., 6901., 163840)
    opacities, rows = {}, []
    for name, mass, ppm, lines in catalogues():
        nu = lines.wav.values
        s = strength(lines, temp)
        width = gamma_hitran(1., temp, 0., lines.Tdpair.values, lines.airbrd.values,
                             lines.selbrd.values) + gamma_natural(lines.A.values)
        tau = column(grid, nu, s, width, temp, mass, ppm)
        opacities[name] = tau
        rows.append(dict(gas=name, lines=len(lines), ppm=ppm, peak=tau.max()))
        print(name, len(lines), tau.max(), flush=True)
    np.savez("traces.npz", grid=grid, **opacities)
    pd.DataFrame(rows).to_csv("traces.csv", index=False)


def screen(c, m, targets, centers, grid, tau):
    w, y, err, f, good, rotation, rv = read_order(c, m)
    sigma = np.hypot(err, .016 if c == "A" else .014)
    keep = good & (w > w[0]+.001) & (w < w[-1]-.001)
    for rest in centers:
        keep &= abs(velocity(w, rest, rv)) > 100
    ref, _ = control(w, y, sigma, f, keep)
    whiten, _ = whitening(y-ref, sigma, keep)
    v = C*np.log(w)
    nu = 1e4*(1+rv/C)/w
    lo, hi = np.searchsorted(grid, [nu[-1]-4., nu[0]+4.])
    dv = np.arange(-60, 61)*C*np.log(grid[1]/grid[0])
    ip = np.exp(-4*np.log(2)*(dv/fwhm(w.mean()))**2)
    kernel = np.asarray(convolve_rigid_rotation(ip, dv, rotation))
    templates = np.column_stack([np.interp(nu, grid[lo:hi], np.convolve(
        column[lo:hi], kernel/kernel.sum(), mode="same")) for column in tau.values()])
    g = -ref[:, None]*templates
    transform = whiten(keep)
    jac = modes(v, ref)
    train = orthramp(transform(y-ref), transform(jac), transform(g), np.ones(keep.sum()),
                     nonnegative=True)
    # Limit the largest extra depression to 10% in this linear diagnostic.
    cap = np.minimum(1., .1/np.maximum(templates.max(axis=0), 1.e-20))
    a = np.minimum(np.asarray(train["amplitude"]), cap)
    for t in targets:
        core = good & (abs(velocity(w, t, rv)) <= 50)
        if core.sum() < 8:
            continue
        trans = whiten(core)
        local = orthramp(trans(y-ref), trans(jac[:, [0, 3]]), trans(g),
                         np.ones(core.sum()), nonnegative=True)
        gain = lambda o, x: np.asarray(2*o["score"]*x-o["q"]*x**2)
        bounded = np.minimum(np.asarray(local["amplitude"]), cap)
        ctrl_gain, predicted, upper = gain(train, a), gain(local, a), gain(local, bounded)
        for i, gas in enumerate(tau):
            yield dict(component=c, order=m, target=t, gas=gas, fraction=a[i], cap=cap[i],
                       control=ctrl_gain[i], predicted=predicted[i],
                       local=upper[i], depth=a[i]*templates[core, i].max())
    # Strongest well-sampled off-target window for each response, with no
    # residual-based selection. It is part of the same control fit.
    for i, gas in enumerate(tau):
        pick, power = select_orthramp_windows(v[keep], np.asarray(train["normal_responses"][:, i]),
            v[keep][::5], half_width=40., nuisance=transform(jac[:, [0, 3]]), guard=15., max_gap=4.)
        if len(pick):
            yield dict(component=c, order=m, target=0., gas=gas, fraction=a[i],
                       window=np.exp(pick[0]/C)/(1+rv/C), sensitivity=a[i]*np.sqrt(power[0]))


if __name__ == "__main__":
    if sys.argv[1] == "library":
        library()
    else:
        table = pd.read_csv("table4.csv")
        # Hold out one known HF line, leaving the second among the controls.
        table.loc[len(table), ["order", "rest_um"]] = [75, 1e4/4230.755746]
        table["order"] = table.order.astype(int)
        tau = dict(np.load("data/traces.npz"))
        grid = tau.pop("grid")
        tau.update(iron(grid))
        rows = []
        for m, group in table.groupby("order"):
            for c in "AB":
                rows.extend(screen(c, m, group.rest_um.replace(GROUP).unique(),
                                   table.rest_um, grid, tau))
            print(m, len(rows), flush=True)
        pd.DataFrame(rows).to_csv("absorbers.csv", index=False, float_format="%.9g")
