"""Compare CO and water profile changes at the K-band features."""

import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.special import voigt_profile

from exojax.database.core.broadening import gamma_exomol, gamma_natural
from exojax.utils.information import orthramp

from alternatives import change
from blends import compare
from catalog import CO, carbon_monoxide, states
from check_atlas import C
from joint import marginalize, sky_modes
from model import Order
from opacity import line_parameters, xs
from telluric import VMR, column_templates, parameters


def carbon(model):
    b, grid = model.bg, model.grid
    t, p = b["temp"], b["pressure"]
    lines = carbon_monoxide()
    lines = lines[lines.nu.between(grid[0]-10, grid[-1]+10) & (lines.S >= b["cutoff"])]
    if lines.empty:
        return
    unit = model.units * 7.e-4*np.exp(model.p[1])
    def absorb(d, scale=1.):
        return unit*xs(grid, d, CO, t, p*scale)
    old = absorb(lines)
    yield "CO_half", -.5*old
    yield "CO_narrow", absorb(lines, .5)-old
    yield "CO_red_1kms", absorb(lines.assign(nu=lines.nu*(1.-1./C)))-old
    # Keep Li2015 intensities. Change only measured vacuum positions and
    # HITRAN H2/He widths, temperature exponents and pressure shifts.
    hit = np.loadtxt("data/co_width.csv", delimiter=",")
    dist = abs(lines.nu.values[:, None]-hit[:, 2])
    indices = dist.argmin(1)
    hit = hit[indices]
    use = (dist.min(1) < .03) & (abs(lines.el.values-hit[:, 5]) < .1)
    lines, hit = lines[use], hit[use]
    if lines.empty:
        return
    assert len(np.unique(hit[:, 2])) == len(hit)
    nu, strength, sigma, _ = line_parameters(lines, CO, t, p)
    gamma = gamma_natural(lines.A.values)[None, :]
    centers = hit[:, 2][None, :]
    for k, fraction in [(8, .85), (11, .15)]:
        pressure = fraction*p[:, None]/1.01325
        gamma = gamma + gamma_exomol(pressure, t[:, None], hit[:, k+1], hit[:, k])
        centers = centers + pressure * hit[:, k+2]
    updated = np.zeros_like(model.tau)
    radius = np.select([lines.S >= 1e-24, lines.S >= 1e-25], [10., 4.], 2.)
    for i in range(len(nu)):
        x = grid-centers[:, i, None]
        shape = voigt_profile(x, sigma[:, i, None], gamma[:, i, None])
        updated += np.where(abs(x) < radius[i], shape*strength[:, i, None], 0.)
    yield "CO_HITRAN", unit*updated-absorb(lines)


def proposals(model, selected):
    _, extra = compare(model)
    yield "CH4", extra[:, 3]
    for name, tau in carbon(model):
        yield name, model.response(tau)
    lines = model.lines
    q = states()["labels"]
    branch = np.all(q[lines.u]-q[lines.l] == [0, 0, 1, 1, 2, -1], axis=1)
    sub = lines[branch & (lines.S >= 2.e-24)]
    old = model.absorption(sub)
    yield "branch_half", model.response(-.5*old)
    yield "branch_narrow", model.response(change(model, sub, "width", .5, old))
    for row in selected.itertuples():
        line = lines[(lines.u == row.u) & (lines.l == row.l)]
        assert len(line) == 1
        delta = change(model, line, row.kind, row.value, model.absorption(line))
        yield f"{row.u}_{row.kind}", model.response(delta)


def run(prefix, orders, choices):
    atmosphere = np.load("data/hitran/standard_atmosphere.npz")
    params = [parameters(name, atmosphere) for name in VMR]
    with ZipFile("data/each_epoch_spectra.zip") as z:
        bvc = np.loadtxt(z.open("each_epoch_spectra/BVCs.txt"))
    table = pd.read_csv("table4.csv")
    rows = []
    for m in orders:
        selected = choices[(choices.order == m) & choices.kind.isin(["strength", "width"])]
        sites = list(table[table.order == m].rest_um)
        if m == 76:
            sites.append(2.352295)
        sky = {t: (*column_templates(t, params), bvc) for t in sites}
        for c in "AB":
            model = Order(c, m, sites)
            names, bank = zip(*proposals(model, selected))
            bank = np.column_stack(bank)
            train = model.whiten(model.keep)
            fit = orthramp(train(model.y-model.ref), train(model.jac), train(bank),
                           np.ones(model.keep.sum()))
            amp = np.clip(np.asarray(fit["amplitude"]), -1., 1.)
            for rest in sites:
                mask = model.mask(rest)
                if mask.sum() < 8:
                    continue
                _, nuisance = sky_modes(model, rest, *sky[rest])
                project = marginalize(model, mask, nuisance)
                g = project(bank)
                y = project(model.y-model.ref)
                y2 = project(model.y-model.direct)
                # The direct atmosphere already includes methane.
                direct = 2*y2@g-np.sum(g*g, axis=0)
                direct[0] += 2*g[:, 0]@g[:, 0]
                v = C*np.log(model.wave/rest)
                local = project(np.column_stack([model.ref, model.ref*v]))
                ortho = orthramp(y, local, g, np.ones(len(y)))
                score, q = [np.asarray(ortho[k]) for k in ("score", "q")]
                rows.append(pd.DataFrame(dict(component=c, order=m, target=rest, proposal=names,
                    fixed=2*y@g-np.sum(g*g, axis=0), direct=direct, free=2*score-q, control=amp,
                    predicted=amp*(2*score-amp*q), sensitivity=np.sqrt(np.maximum(q, 0.)))))
            print(m, c, flush=True)
        pd.concat(rows).to_csv(prefix+".csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    prefix, *orders = sys.argv[1:]
    from pathlib import Path
    choices = pd.concat([pd.read_csv(f) for f in Path("mceg/evidence").glob("*_chosen.csv")])
    run(prefix, list(map(int, orders)), choices)
