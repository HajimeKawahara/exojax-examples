"""Refit the atmosphere on controls after changing a set of water energies."""

from copy import copy
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

from family import SITES, followup, predictions
from joint import marginalize, sky_modes
from model import Order, updates
from telluric import VMR, column_templates, parameters


def changed(base, shifts):
    if not shifts:
        return base
    lines = base.lines
    old = lines[lines.u.isin(shifts) | lines.l.isin(shifts)]
    du = old.u.map(shifts).fillna(0.)
    dl = old.l.map(shifts).fillna(0.)
    new = old.assign(nu=old.nu+du-dl, el=old.el+dl)
    delta = (base.absorption(new)-base.absorption(old))/(5e-4*np.exp(base.p[0]))
    water = base.bg["h2o"] + delta
    assert water.min() > -1.e-6
    model = copy(base)
    model.bg = base.bg | {"h2o": np.maximum(0., water)}
    model.fit()
    return model


def compare(base, site, sky):
    rest, level, *others = site
    core = base.mask(rest)
    if core.sum() < 8:
        return
    _, modes = sky_modes(base, rest, *sky)
    transform = marginalize(base, core, modes)
    for name, changes in predictions(site):
        for field in (False, True):
            # Allow neighbouring strict, multi-edge W2024 corrections in both
            # models. Keep the tested blend fixed when dropping the main ID.
            common = updates() if field else {}
            for i in changes:
                common.pop(i, None)
            full = changed(base, common | changes)
            null = changed(base, common)
            blend = {i: changes[i] for i in others}
            drop = changed(base, common | blend) if others else null
            def gain(old):
                r = transform(base.y-old.direct)
                g = transform(full.direct-old.direct)
                return g @ (2*r-g)
            frozen = null.level_response(changes)
            fixed = transform(frozen)
            p = full.diagnostics()
            yield dict(**p, target=rest, level=level, blend=" ".join(map(str, others)),
                       prediction=name, field=field,
                       delta=changes[level], pixels=core.sum(), joint=gain(null),
                       increment=gain(drop), frozen=fixed @ (2*transform(base.y-null.direct)-fixed),
                       rms_before=null.diagnostics()["rms_direct"],
                       d_rv=full.p[3]-null.p[3], d_log_water=full.p[0]-null.p[0])


if __name__ == "__main__":
    prefix, *orders = sys.argv[1:]
    sites = [SITES, followup()]
    centers = [s[0] for d in sites for group in d.values() for s in group]
    atmosphere = np.load("data/hitran/standard_atmosphere.npz")
    params = [parameters(name, atmosphere) for name in VMR]
    with ZipFile("data/each_epoch_spectra.zip") as z:
        bvc = np.loadtxt(z.open("each_epoch_spectra/BVCs.txt"))
    rows = []
    for m in map(int, orders):
        models = [Order(c, m, centers) for c in "AB"]
        for group in sites:
            for site in group.get(m, []):
                sky = (*column_templates(site[0], params), bvc)
                for model in models:
                    rows.extend(compare(model, site, sky))
                print(m, site[0], len(rows), flush=True)
        pd.DataFrame(rows).to_csv(prefix+".csv", index=False, float_format="%.9g")
