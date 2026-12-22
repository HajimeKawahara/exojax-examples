"""Stress-test K orders with HITEMP methane and three minor CO isotopologues."""

from functools import cache
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from exojax.database.core.broadening import doppler_sigma, gamma_natural, gamma_hitran, gamma_exomol
from exojax.opacity.initspec import init_modit
from exojax.opacity.modit.modit import xsvector_zeroscan

from catalog import CO, partition, strengths
from hitran_lines import strength
from model import Order, updates
from opacity import widths

ISOTOPES = {"13C-16O": 29.0, "12C-18O": 30., "12C-17O": 29.}


@cache
def methane():
    return pd.DataFrame(dict(np.load("data/methane.npz")))


@cache
def carbon(name):
    base = f"data/{name}__Li2015"
    u, l, a, nu = np.loadtxt(base+".trans.bz2", unpack=True)
    u, l = u.astype(int)-1, l.astype(int)-1
    e, g, j = np.loadtxt(base+".states.bz2", usecols=[1, 2, 3], unpack=True)
    return pd.DataFrame(dict(wav=nu, A=a, el=e[l], g=g[u], jl=j[l].astype(int),
                             ju=j[u].astype(int)))


def opacity(model, name):
    grid, t, p = model.grid, model.bg["temp"], model.bg["pressure"]
    step = np.log(grid[1]/grid[0])
    n = int(12/(grid[1]-grid[0]))
    ext = grid[0]*np.exp(np.arange(-n, len(grid)+n+len(grid)%2)*step)
    lines = methane() if name == "CH4" else carbon(name)
    lines = lines[lines.wav.between(ext[0], ext[-1])]
    if lines.empty:
        return np.zeros_like(model.tau)
    nu = lines.wav.values
    cont, idx, res, pm = init_modit(nu, ext)
    sigma = np.asarray(doppler_sigma(res, t, ISOTOPES.get(name, 16.)))
    if name == "CH4":
        # Air widths are only a sensitivity proxy for substellar broadening.
        s = [strength(lines, temp) for temp in t]
        gamma = np.asarray(gamma_hitran(p[:, None], t[:, None], 0., lines.Tdpair.values,
                                        lines.airbrd.values, lines.selbrd.values))
    else:
        pf = partition(f"data/{name}__Li2015")
        s = [strengths(temp, lines.A.values, lines.g.values, nu, lines.el.values, pf)
             for temp in t]
        gamma = np.zeros((len(t), len(nu)))
        for gas, fraction in [("H2", .85), ("He", .15)]:
            a, exponent = widths(CO, gas)[:, lines.jl.values, lines.ju.values]
            gamma += gamma_exomol(p[:, None]*fraction, t[:, None], exponent, a)
    result = []
    for i, width in enumerate(gamma):
        ng = (width+gamma_natural(lines.A.values))*res/nu
        nodes = np.geomspace(ng.min()*.99, ng.max()*1.01, 48)
        row = xsvector_zeroscan(cont, idx, res, pm, sigma[i], ng, s[i], ext, nodes)
        result.append(np.asarray(row)[n:n+len(grid)])
    return model.units*np.maximum(np.array(result), 0.)


def compare(model):
    # de Regt et al. (2026), Table C.1. Use the more permissive 17O limit
    # of the two chemistry models for each object as a stress test.
    ratios = [1/74., 10**(-3.15 if model.component == "A" else -3.09),
              10**(-3.35 if model.component == "A" else -3.26)]
    ch4 = opacity(model, "CH4")
    minors = [r*opacity(model, name) for name, r in zip(ISOTOPES, ratios)]
    def depth(x):
        return model.optical_depth(x) + 7e-4*np.exp(x[1])*sum(minors) + 2e-5*np.exp(x[7])*ch4
    def loss(x):
        pred = model.observe(model.emit(depth(x)), x[:7])
        res = ((model.y-pred)/model.sigma)[model.keep]
        return np.r_[res, x[:3]/.8, x[3], x[5:7]/.3, x[7]/1.5]
    bound = np.array([1.8, 1.8, 1.8, 3., 60., 1., 1., 3.])
    fit = least_squares(loss, np.r_[model.p, 0.], bounds=(-bound, bound), loss="soft_l1")
    if not fit.success:
        raise ValueError(fit.message)
    x = fit.x
    old = model.direct
    model.p = x[:7]
    model.tau = depth(x)
    model.flux = model.emit(model.tau)
    model.direct = model.observe(model.flux, model.p)
    result = model.diagnostics()
    result.update(ch4=2e-5*np.exp(x[7]), original_rms=np.std((model.y-old)[model.keep]))
    # Assess the entire contribution of a missing species as an upper bound.
    delta = [7e-4*np.exp(x[1])*d for d in minors] + [2e-5*np.exp(x[7])*ch4]
    responses = [-model.response(-d) for d in delta]
    return result, np.column_stack(responses + [model.level_response(updates())])


if __name__ == "__main__":
    prefix, *orders = sys.argv[1:]
    table = pd.read_csv("table4.csv")
    fits, scores = [], []
    for m in map(int, orders):
        for c in "AB":
            model = Order(c, m, [2.342557515])
            fit, response = compare(model)
            fits.append(fit)
            for rest in table.loc[table.order == m, "rest_um"]:
                core = model.mask(rest)
                gain, direct = model.gains(core, response)
                # For species additions the direct reference must exclude the
                # species. Model.direct already contains all four absorbers.
                direct[:-1] += 2*np.sum(model.whiten(core)(response[:, :-1])**2, axis=0)
                row = dict(component=c, order=m, target=rest,
                           proposal=list(ISOTOPES)+["CH4", "W2024"], fixed=gain,
                           physical=direct, trough=response[core].min(axis=0),
                           rms=np.std((model.y-model.ref)[core]))
                scores.append(pd.DataFrame(row))
            print(c, m, fit["rms_direct"], fit["ch4"], flush=True)
        pd.DataFrame(fits).to_csv(prefix+"_fit.csv", index=False, float_format="%.9g")
        pd.concat(scores).to_csv(prefix+"_scores.csv", index=False, float_format="%.9g")
