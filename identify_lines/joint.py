"""Check the effect of blends and telluric uncertainty on fixed level updates."""

import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular

from check_atlas import C
from model import Order, updates
from telluric import V, VMR, column_templates, parameters

# Distinct sites only. Use a single core for each overlapping Table 4 pair.
SITES = {118: [(1.52085, 153353)], 88: [(2.02351, 153353, 169454)],
         76: [(2.342557515, 153353)], 85: [(2.08698, 198288), (2.09493, 203869),
                                            (2.08420, 116964, 164137)],
         121: [(1.48459, 198288, 209836)], 114: [(1.578434349, 203869)],
         115: [(1.560169611, 198288), (1.56390, 198266, 186612)],
         120: [(1.50227, 332907, 76267)]}


def sky_modes(model, rest, transmission, slopes, bvc):
    v = C * (model.wave[:, None]/rest/(1+bvc/C)-1)
    trans = np.interp(v, V, transmission).mean(1)
    sky = model.ref[:, None]*np.stack([np.interp(v, V, s).mean(1) for s in slopes], axis=1)
    # Independent 10% column errors, 1% offset and 0.2 km/s calibration error.
    nuisance = np.column_stack([.1*sky, .01*model.ref,
                                .2*np.gradient(model.ref, C*np.log(model.wave))])
    return trans, nuisance


def marginalize(model, mask, nuisance):
    whiten = model.whiten(mask)
    modes = whiten(nuisance)
    chol = np.linalg.cholesky(np.eye(mask.sum()) + modes @ modes.T)
    return lambda x: solve_triangular(chol, whiten(x), lower=True)


def evaluate(model, site, transmission, slopes, bvc, changes=None):
    rest, main, *other = site
    core = model.mask(rest)
    if core.sum() < 8:
        return []
    trans, nuisance = sky_modes(model, rest, transmission, slopes, bvc)
    if changes is None:
        changes = updates()
    first = {main: changes[main]}
    second = {k: changes[k] for k in other}
    a = model.level_response(first)
    b = model.level_response(second)
    both = model.level_response(first | second) if second else a
    responses = np.stack([a, b, both], axis=1)
    rows = []
    for name, mask in [("marginal", core), ("clear", core & (trans >= .85))]:
        if mask.sum() < 8:
            continue
        transform = marginalize(model, mask, nuisance)
        g = transform(responses)
        norm = np.linalg.norm(g, axis=0)
        cosine = g[:, 0] @ g[:, 1] / max(1e-20, norm[0]*norm[1])
        row = dict(component=model.component, order=model.m, target=rest, mode=name,
                   level=main, partner=other[0] if other else 0, pixels=mask.sum(),
                   cosine=cosine, sensitivity=norm[0])
        for suffix, ref in [("", model.ref), ("_direct", model.direct)]:
            r = transform(model.y - ref)
            first_gain, second_gain, joint = 2*r@g - norm**2
            row.update({"main"+suffix: first_gain, "other"+suffix: second_gain,
                        "joint"+suffix: joint, "increment"+suffix: joint-second_gain})
        rows.append(row)
    return rows


if __name__ == "__main__":
    prefix, *orders = sys.argv[1:]
    atmosphere = np.load("data/hitran/standard_atmosphere.npz")
    params = [parameters(name, atmosphere) for name in VMR]
    with ZipFile("data/each_epoch_spectra.zip") as archive:
        bvc = np.loadtxt(archive.open("each_epoch_spectra/BVCs.txt"))
    extra = [s[0] for targets in SITES.values() for s in targets]
    rows = []
    for order in map(int, orders):
        models = [Order(c, order, extra) for c in "AB"]
        for site in SITES[order]:
            trans, slopes = column_templates(site[0], params)
            for model in models:
                rows.extend(evaluate(model, site, trans, slopes, bvc))
        pd.DataFrame(rows).to_csv(prefix+".csv", index=False, float_format="%.9g")
        print(order, len(rows), flush=True)
