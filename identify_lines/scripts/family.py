"""Compare the same level change at distinct transitions, including null tests."""

import sys
from functools import cache
from zipfile import ZipFile

import numpy as np
import pandas as pd

from catalog import states
from joint import SITES, evaluate, marginalize, sky_modes
from model import Order
from profiles import velocity
from telluric import VMR, column_templates, parameters

# The first ID is the level being tested. Other IDs define fixed blends.
# A second extraction of the same wavelength is a check, never an extra line.
SITES = {**SITES, 84: [(2.117748, 153353)], 87: [(2.057805, 245991), (2.054580, 289313)],
         88: SITES[88]+[(2.016166, 148216), (2.016866, 158510, 148224)],
         99: [(1.79740, 148216, 158510, 148224)],
         100: [(1.79740, 148216, 158510, 148224), (1.78675, 289313)],
         101: [(1.771051, 245991)], 116: [(1.543597, 209836, 289313)],
         118: SITES[118]+[(1.52595, 245991)], 119: [(1.507832, 148216)],
         120: SITES[120]+[(1.495066, 158510, 148224)]}


@cache
def extended_network():
    return pd.read_csv("mceg/evidence/network.csv", index_col="level").delta


def followup():
    sites = {}
    table = pd.read_csv("followup.csv", keep_default_na=False)
    for row in table.itertuples():
        additional = [int(i) for i in row.blend.split()]
        sites.setdefault(row.order, []).append((row.target, row.level, *additional))
    return sites


EMPIRICAL = {245991: -.30, 295408: -.40, 203837: -.30, 221775: -.40,
             376928: -.20, 158438: -.30, 158572: -.20, 181174: -.20,
             175273: -.20, 36597: .10}
TWINS = {203837: 192709, 221775: 209863}


def predictions(site):
    z = states()
    changes = {i: z["w24"][i]-z["pok"][i] for i in site[1:]}
    for level in changes:
        if not np.isfinite(changes[level]):
            changes[level] = extended_network()[level]
    assert np.isfinite(list(changes.values())).all()
    yield "W2024", changes
    level = site[1]
    if level in EMPIRICAL:
        change = EMPIRICAL[level]
        adjusted = changes | {level: change}
        yield "A118" if level == 245991 else "empirical", adjusted
        if level in TWINS:
            assert TWINS[level] in site[2:]
            yield "doublet", adjusted | {TWINS[level]: change}


def test(model, site, sky, rows, samples, scans, secondary=False, predict=predictions):
    rest, primary, *others = site
    core = model.mask(rest)
    if core.sum() < 8:
        return
    trans, nuisance = sky_modes(model, rest, *sky)
    transform = marginalize(model, core, nuisance)
    key = dict(component=model.component, order=model.m, target=rest, level=primary)
    sample = pd.DataFrame(dict(**key, v=velocity(model.wave, rest, model.rv)[core],
                               residual=(model.y-model.ref)[core], sigma=model.sigma[core],
                               direct=(model.y-model.direct)[core], trans=trans[core]))
    for name, changes in predict(site):
        for row in evaluate(model, site, *sky, changes):
            rows.append(dict(**row, prediction=name, delta=changes[primary]))
        sample[name] = model.level_response(changes)[core]
    samples.append(sample)
    # Conditional one-dimensional profiles are diagnostics, never the fixed scores.
    _, lab = next(predict(site))
    grid = np.arange(-10, 11)*.05 if secondary else np.arange(-25, 26)*.02
    for level in ([primary] if secondary else lab):
        for delta in grid:
            h = transform(model.level_response(lab | {level: delta}))
            gain = [h @ (2*transform(model.y-ref)-h) for ref in [model.ref, model.direct]]
            scans.append(dict(**key, varied=level, delta=delta, w24=lab[level],
                              gain=gain[0], direct=gain[1]))


def run(prefix, orders, secondary=False, anchored=False):
    predict = predictions
    sites = followup() if secondary else SITES
    if anchored:
        from anchors import groups, predict
        sites = groups()[0]
        secondary = True
    atmosphere = np.load("data/hitran/standard_atmosphere.npz")
    params = [parameters(name, atmosphere) for name in VMR]
    with ZipFile("data/each_epoch_spectra.zip") as archive:
        bvc = np.loadtxt(archive.open("each_epoch_spectra/BVCs.txt"))
    extra = [s[0] for group in sites.values() for s in group]
    rows, samples, scans = [], [], []
    for m in orders:
        models = [Order(c, m, extra) for c in "AB"]
        for site in sites[m]:
            sky = (*column_templates(site[0], params), bvc)
            for model in models:
                test(model, site, sky, rows, samples, scans, secondary, predict)
        print(m, len(rows), len(scans), flush=True)
    for tag, frame in [("fixed", pd.DataFrame(rows)), ("samples", pd.concat(samples)),
                       ("scans", pd.DataFrame(scans))]:
        frame.to_csv(f"{prefix}_{tag}.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    args = sys.argv[2:]
    run(sys.argv[1], [int(m) for m in args if not m.startswith("--")],
        "--followup" in args, "--anchors" in args)
