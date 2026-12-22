"""Test fixed term changes while allowing errors in overlapping water lines."""

import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

from exojax.utils.information import orthramp_gaussian
from anchors import groups, predict
from joint import sky_modes
from model import Order
from opacity import BASE, xs
from profiles import velocity
from telluric import C, VMR, column_templates, parameters


def local_modes(model, site):
    # Finite differences about the same unmodified atmosphere for both
    # hypotheses. Match the wing cuts and the pressure convention in xs.
    d = model.lines
    near = d[abs(C*(1.e4/d.nu/site[0]-1.)) <= 70.]
    known = near.u.isin(site[1:]) | near.l.isin(site[1:])
    selected = pd.concat([near[known], near[~known].nlargest(8, "S")])
    b = model.bg
    modes = []
    for idx in selected.index:
        line = d.loc[[idx]]
        old = model.absorption(line)
        def width(scale):
            x = xs(model.grid, line, BASE, b["temp"], scale*b["pressure"], b["h2"], b["wings"])
            return model.units*x*5.e-4*np.exp(model.p[0])
        def shift(delta):
            return model.absorption(line.assign(nu=line.nu+delta))
        for strength, op, step in [(.1, lambda k: (1+k)*old, .05),
                                   (.3, lambda k: width(1+k), .05),
                                   (.02, shift, .005)]:
            delta = model.response(op(step)-old)-model.response(op(-step)-old)
            modes.append(delta*strength/(2*step))
    return np.column_stack(modes), selected


def compare(model, site, sky):
    t, u = site[:2]
    core = model.mask(t)
    if core.sum() < 12:
        return
    _, nuisance = sky_modes(model, t, *sky)
    local, lines = local_modes(model, site)
    v = velocity(model.wave, t, model.rv)
    control = np.column_stack([model.ref, model.ref*v/50., np.gradient(model.ref, v)])
    whiten = model.whiten(core)
    def design(a, width):
        return np.pad(whiten(a), ((0, 64-core.sum()), (0, width-a.shape[1])))
    fixed = design(control, 3)
    for name, changes in predict(site):
        other = {i: value for i, value in changes.items() if i != u}
        full = model.level_response(changes)
        previous = model.level_response(other)
        template = design(np.column_stack([full, previous]), 2)
        for scale in [0., 1., 3.]:
            modes = design(np.column_stack([nuisance, scale*local]), 64)
            row = dict(component=model.component, order=model.m, target=t, level=u,
                       prediction=name, scale=scale, pixels=core.sum(), lines=len(lines),
                       upper=" ".join(map(str, lines.u)))
            for label, ref in [("", model.ref), ("_direct", model.direct)]:
                r = np.pad(whiten(model.y-ref), (0, 64-core.sum()))
                result = orthramp_gaussian(r, fixed, template, np.ones(64), gaussian_modes=modes)
                gain = 2*np.asarray(result["score"])-np.asarray(result["q"])
                row["fixed"+label] = gain[0]
                row["increment"+label] = gain[0]-gain[1]
                if not label:
                    row["sensitivity"] = np.sqrt(float(result["q"][0]))
                    row["amplitude"] = float(result["amplitude"][0])
            yield row


if __name__ == "__main__":
    prefix, *orders = sys.argv[1:]
    params = [parameters(n, np.load("data/hitran/standard_atmosphere.npz")) for n in VMR]
    with ZipFile("data/each_epoch_spectra.zip") as z:
        bvc = np.loadtxt(z.open("each_epoch_spectra/BVCs.txt"))
    tests = groups()[0]
    centers = [s[0] for g in tests.values() for s in g]
    rows = []
    for m in map(int, orders):
        for c in "AB":
            model = Order(c, m, centers)
            for site in tests[m]:
                sky = (*column_templates(site[0], params), bvc)
                rows.extend(compare(model, site, sky))
            print(m, c, len(rows), flush=True)
        pd.DataFrame(rows).to_csv(prefix+".csv", index=False, float_format="%.9g")
