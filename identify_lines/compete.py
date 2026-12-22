"""Compare trace gas absorption with changes to the same water blends."""

import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.special import voigt_profile

from exojax.database.core.broadening import doppler_sigma, gamma_hitran, gamma_natural
from hitran_lines import DTYPE, records, strength
from joint import marginalize, sky_modes
from model import Order
from opacity import BASE, xs
from profiles import velocity
from sulfur import depth
from telluric import VMR, column_templates, parameters


def chloride():
    raw = np.fromfile("data/candidates.par", dtype=DTYPE)
    r = raw[(raw["id"].astype(int) == 15) & np.isin(raw["iso"], [b"1", b"2"])]
    d = records(r)
    # Select the strong 35Cl lines before inspecting any flux.
    strong = d[(d.iso == 1) & (strength(d, 1300.) >= 2.5e-21)]
    centers = dict(zip(strong.wav, 1e4/strong.wav))
    centers[5739.262524] = 1.742305  # Use both lobes of the published pair.
    return d, centers


def hcl_depth(model, lines):
    """Per ppm at HITRAN natural isotopic abundances. Use air widths as a proxy."""
    g = model.grid
    d = lines[lines.wav.between(g.min()-10., g.max()+10.)]
    t, p = model.bg["temp"], model.bg["pressure"]
    nu = d.wav.values
    mass = np.where(d.iso == 1, 35.977, 37.974)
    s = np.stack([strength(d, temp) for temp in t])
    gamma = np.asarray(gamma_hitran(p[:, None], t[:, None], 0., d.Tdpair.values,
                       d.airbrd.values, d.selbrd.values) + gamma_natural(d.A.values))
    sigma = np.asarray(doppler_sigma(nu, t[:, None], mass))
    tau = np.zeros_like(model.tau)
    for j, center in enumerate(nu):
        a, b = np.searchsorted(g, [center-10., center+10.])
        tau[:, a:b] += s[:, j, None]*voigt_profile(
            g[a:b]-center, sigma[:, j, None], gamma[:, j, None])
    return model.units*tau*1.e-6


def water_variants(model):
    yield "original", 0.
    lines = model.lines
    if model.m == 103:
        pair = lines[lines.u.isin([221775, 209863]) & lines.l.isin([203752, 192630])]
        assert len(pair) == 2
        tau = model.absorption(pair)
        for scale in [.75, .5, .25, .1]:
            yield f"pair*{scale}", (scale-1.)*tau
        yield "pair-0.4", model.absorption(pair.assign(nu=pair.nu-.4))-tau
    if model.m == 90:
        weak = lines[(lines.u == 16189) & (lines.l == 22774)]
        strong = lines[(lines.u == 49099) & (lines.l == 60151)]
        assert len(weak) == len(strong) == 1
        b = model.bg
        for scale in [1.25, 1.5, 2.]:
            yield f"weak*{scale}", (scale-1.)*model.absorption(weak)
            wide = xs(model.grid, strong, BASE, b["temp"], scale*b["pressure"],
                      b["h2"], b["wings"])
            yield f"width*{scale}", model.units*wide*5e-4*np.exp(model.p[0])-model.absorption(strong)
        yield "BT2", model.absorption(strong.assign(nu=strong.nu+.036614))-model.absorption(strong)


def run(name, gas, orders):
    if gas == "HCl":
        lines, centers = chloride()
        ppm = [0., .2, .4, 1., 2., 5., 10., 20., 50.]
    else:
        assert gas == "H2S"
        lines = pd.DataFrame(dict(np.load("data/ayt.npz")))
        centers = {5047.143243: 1.98139}
        ppm = [0., 10., 25., 50., 70., 90., 120.]
    params = [parameters(n, np.load("data/hitran/standard_atmosphere.npz")) for n in VMR]
    with ZipFile("data/each_epoch_spectra.zip") as z:
        bvc = np.loadtxt(z.open("each_epoch_spectra/BVCs.txt"))
    rows = []
    for m in orders:
        for c in "AB":
            model = Order(c, m, list(centers.values()))
            tau = hcl_depth(model, lines) if gas == "HCl" else depth(model, lines)
            assert np.isfinite(tau).all() and tau.min() >= 0.
            for variant, water in water_variants(model):
                response = np.column_stack([model.response(water+x*tau) for x in ppm])
                for nu, rest in centers.items():
                    if variant != "original" and rest not in (1.742305, 1.98139):
                        continue
                    mask = model.mask(rest)
                    if mask.sum() < 12:
                        continue
                    sky, modes = sky_modes(model, rest, *column_templates(rest, params), bvc)
                    trans = marginalize(model, mask, modes)
                    g = trans(response)
                    v = velocity(model.wave, rest, model.rv)
                    q, _ = np.linalg.qr(trans(np.column_stack([model.ref, model.ref*v/50.])))
                    def free(x):
                        return x - q@(q.T@x)
                    def gain(ref, adjust=False):
                        r, delta = trans(model.y-ref)[:, None], g
                        if adjust:
                            r, delta = free(r), free(g)
                        return np.sum(delta*(2*r-delta), axis=0)
                    rows.append(pd.DataFrame(dict(component=c, order=m, target=rest, nu=nu,
                        gas=gas, ppm=ppm, water=variant, pixels=mask.sum(),
                        clear=(sky[mask] >= .85).mean(), fixed=gain(model.ref),
                        direct=gain(model.direct), tilt=gain(model.ref, True),
                        tilt_direct=gain(model.direct, True), sensitivity=np.linalg.norm(g, axis=0),
                        depth=-response[mask].min(axis=0))))
            print(c, m, len(rows), flush=True)
    pd.concat(rows).to_csv(name+".csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], list(map(int, sys.argv[3:])))
