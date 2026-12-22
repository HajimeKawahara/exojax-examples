"""Compare fixed rest-frequency changes with linear pressure shifts in the same lines."""

import sys

import numpy as np
import pandas as pd
from scipy.special import voigt_profile

from family import EMPIRICAL, SITES, TWINS, extended_network, followup
from model import Order
from opacity import BASE, line_parameters


def shifted(model, lines, delta):
    b = model.bg
    nu, s, sigma, gamma = line_parameters(lines, BASE, b["temp"], b["pressure"], b["h2"])
    radius = np.select([lines.S >= 1e-24, lines.S >= 1e-25], [10., 4.], 2.)*b["wings"]
    def opacity(factor):
        result = np.zeros_like(model.tau)
        for j, center in enumerate(nu):
            distance = model.grid[None, :] - (center + factor*delta[j])[:, None]
            profile = voigt_profile(distance, sigma[:, j, None], gamma[:, j, None])
            result += np.where(abs(distance) < radius[j], profile*s[:, j, None], 0.)
        return result*model.units*5e-4*np.exp(model.p[0])
    return opacity


def compare(model, site):
    rest, main, *blend = site
    net = extended_network()
    ids = [main] + blend
    change = {i: net[i] for i in ids}
    if main in EMPIRICAL:
        change[main] = EMPIRICAL[main]
        if main in TWINS:
            change[TWINS[main]] = EMPIRICAL[main]
    lines = model.lines
    sub = lines[lines.u.isin(change) | lines.l.isin(change)]
    delta = sub.u.map(change).fillna(0.) - sub.l.map(change).fillna(0.)
    patch = shifted(model, sub, delta.values)
    p = model.bg["pressure"]
    original = patch(np.zeros_like(p))
    np.testing.assert_allclose(original, model.absorption(sub), rtol=1e-8, atol=1.e-9)
    # Preserve integrated strengths to isolate the effect of moving the centers.
    # P* is the pressure at which the linear shift equals the fixed change.
    scales = [0., .5, 1., 2., 3., 4., 6., 8., 12., 16., 24., 40.]
    bank = np.column_stack([model.response(patch(p/k if k else np.ones_like(p))-original)
                            for k in scales])
    core = model.mask(rest)
    fixed, direct = model.gains(core, bank)
    return pd.DataFrame(dict(component=model.component, order=model.m, target=rest,
                             level=main, shift=change[main], pstar_bar=scales,
                             fixed=fixed, direct=direct))


if __name__ == "__main__":
    prefix, *orders = sys.argv[1:]
    sites = {m: list(group) for m, group in SITES.items()}
    for m, group in followup().items():
        sites.setdefault(m, []).extend(s for s in group if s[1] in
                                       [198257, 351569, 401393, 203837, 221775, 295408])
    rows = []
    for m in map(int, orders):
        for c in "AB":
            model = Order(c, m, [s[0] for s in sites[m]])
            for site in sites[m]:
                if model.mask(site[0]).sum() >= 8:
                    rows.append(compare(model, site))
            print(c, m, len(rows), flush=True)
    pd.concat(rows).to_csv(prefix+".csv", index=False, float_format="%.10g")
