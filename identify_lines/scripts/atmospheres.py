"""Test fixed proposals under alternative thermal profiles fitted off target."""

import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

from anchors import groups, predict
from catalog import states
from joint import marginalize, sky_modes
from model import Order
from opacity import background
from profiles import velocity
from telluric import VMR, column_templates, parameters

GRID = [(1300., .10), (1100., .13), (1300., .16), (1500., .16), (1300., .21), (1500., .10)]


def proposals(model, sites):
    if model.m == 90:
        from sulfur import depth
        tau = depth(model, pd.DataFrame(dict(np.load("data/ayt.npz"))))
        for x in [25, 90]:
            yield 1.98139, f"H2S{x}", model.response(x*tau)
    elif model.m in [76, 77, 79]:
        from alternatives import change
        q, d = states()["labels"], model.lines
        branch = np.all(q[d.u]-q[d.l] == [0, 0, 1, 1, 2, -1], axis=1)
        sub = d[branch & (d.S >= 2.e-24)]
        old = model.absorption(sub)
        for kind in ["width", "strength"]:
            delta = model.response(change(model, sub, kind, .5, old))
            for target in pd.read_csv("table4.csv").query("order == @model.m").rest_um:
                yield target, kind, delta
    else:
        for site in sites[model.m]:
            name, shifts = list(predict(site))[-1]
            yield site[0], name, model.level_response(shifts)
            if model.m == 73:
                # Move the other spin component too. Compare the intensity
                # change implied by HITRAN at the same updated positions.
                from anchors import shifts as sources
                net, _ = sources()
                pair = shifts | {i: net[i] for i in [389369, 357931]}
                lines = model.lines
                old = lines[lines.u.isin(pair) | lines.l.isin(pair)]
                dl = old.l.map(pair).fillna(0.)
                new = old.assign(nu=old.nu+old.u.map(pair).fillna(0.)-dl, el=old.el+dl)
                selected = new.u.isin([389369, 395357]) & new.l.isin([357931, 376858])
                assert selected.sum() == 2
                tau = model.absorption(new)-model.absorption(old)
                yield site[0], "pair", model.response(tau)
                updated = new.copy()
                updated.loc[selected, "A"] = 24.83
                yield site[0], "pair_A", model.response(model.absorption(updated)-model.absorption(old))


def fit(model, sites, params, bvc):
    if model.m < 80:
        from blends import compare
        diag, _ = compare(model)
    else:
        diag = model.diagnostics()
    z = ((model.y-model.direct)/model.sigma)[model.keep]
    for target, name, delta in proposals(model, sites):
        core = model.mask(target)
        if core.sum() < 8:
            continue
        _, modes = sky_modes(model, target, *column_templates(target, params), bvc)
        trans = marginalize(model, core, modes)
        v = velocity(model.wave, target, model.rv)
        q, _ = np.linalg.qr(trans(np.column_stack([model.ref, model.ref*v/50.,
                                                  np.gradient(model.ref, v)])))
        g = trans(delta)
        row = dict(**diag, target=target, name=name, control=np.sqrt(1.+z*z).mean(),
                   sensitivity=np.linalg.norm(g))
        for key, base in [("fixed", model.ref), ("direct", model.direct)]:
            r = trans(model.y-base)
            row[key] = g@(2*r-g)
            row["free_"+key] = row[key]-(g@q)@((2*r-g)@q)
        yield row


if __name__ == "__main__":
    prefix, *orders = sys.argv[1:]
    params = [parameters(n, np.load("data/hitran/standard_atmosphere.npz")) for n in VMR]
    with ZipFile("data/each_epoch_spectra.zip") as archive:
        bvc = np.loadtxt(archive.open("each_epoch_spectra/BVCs.txt"))
    sites = groups()[0]
    centers = [s[0] for g in sites.values() for s in g]
    rows = []
    for m in map(int, orders):
        for temp, alpha in GRID:
            for c in "AB":
                t0 = temp if c == "A" else temp-80.
                b = None if (temp, alpha) == GRID[0] else background(m, c, t0, alpha)
                model = Order(c, m, centers, b)
                for row in fit(model, sites, params, bvc):
                    rows.append(dict(t0=t0, alpha=alpha, **row))
                print(m, c, t0, alpha, len(rows), flush=True)
                pd.DataFrame(rows).to_csv(prefix+".csv", index=False, float_format="%.9g")
