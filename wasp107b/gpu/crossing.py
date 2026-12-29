"""Propagate synthetic spot crossings through the fixed depth weights."""
import json
import os
from pathlib import Path

from astropy.io import fits
import jax
import numpy as np

from curvature import row
from detector import response, sample
from forecast import ROOT, read
from isotopes import load_iso
from observations import inputs, matched, means, total, Observation
from other import stellar
from retrieval import Fit, fit, forward


def injections(g, nu):
    # Approximate T3 and the already masked middle event. No time residual is fitted.
    cal = np.load("work/noise2/scores.npz")
    errors = cal["error"].astype(float)
    block = g["block"] + 5 * g["d"]
    centers = [21, 52, 62, 72]
    shapes = [(c, w) for c in centers for w in (10, 20, 30)]
    changes = np.zeros((len(block), len(shapes)))
    for i, design in enumerate(cal["fit"]):
        use = block == i
        influence = row(errors[use]**-2, design)
        np.testing.assert_allclose(influence @ design.T, np.tile([1., 0., 0.], (use.sum(), 1)), atol=1.e-8)
        t = (cal["time"][int(i >= 5)] - cal["t0"]) * 1440.
        signals = np.column_stack([np.exp(-4 * np.log(2) * ((t - c) / w)**2) for c, w in shapes])
        changes[use] = influence @ (signals * (design[1] < 1.)[:, None])
    start, weights = response(nu, g, "static")
    wave, hot = stellar(4400)
    cool = fits.getdata(ROOT / "particle/spot3400.fits").astype(float) * wave**2
    events = {}
    for temp, star in ((3400, cool), (4000, stellar(4000)[1])):
        high = np.interp(1.e4 / nu, wave, star) / np.interp(1.e4 / nu, wave, hot)
        contrast = 1. - np.asarray(sample(start, weights, high))
        peak = 300. * contrast / np.mean(contrast[g["d"] == 0])
        for (c, w), shape in zip(shapes, changes.T):
            events[f"{temp}_{c}_{w}"] = peak * shape
    return events


def run():
    assert jax.default_backend() == "gpu" and jax.config.x64_enabled
    dest = Path(os.environ["MCEG_RESULT"])
    g, y = inputs(), np.load(ROOT / "score/released.npy")
    np.testing.assert_allclose(g["b"] @ y, g["u"], rtol=0., atol=1.e-5)
    art, _, _, model = load_iso()
    engine = jax.jit(model)
    events = injections(g, np.asarray(art.nu_grid))
    groups = ["masked" if name.split("_")[1] == "21" else "egress" for name in events]
    delta = np.column_stack(list(events.values()))
    reference = read("isoNative/fits.npz")
    tables = [read("paired" + k + "/fits.npz") for k in ("Means", "Native")]
    output, metrics = {}, {}
    cov = total(g, "correlated")
    for kind, fraction in (("reference", 0.), ("strict", .99)):
        bins, cols = matched(g, fraction)
        lo, hi = means(g, cov, bins), Observation(y, cov, g["wave"], mask=cols)
        def norm2(obs):
            return np.sum(obs.white(obs.observe(delta))**2, axis=0)
        s = norm2(hi) - norm2(lo)
        assert s.min() >= -1.e-9
        d = np.sqrt(np.maximum(s, 0.))
        rows = dict(conditional=dict(zip(events, d)), refits={})
        selected = []
        for tag in ("masked", "egress"):
            i = np.argmax(np.where(np.array(groups) == tag, d, -1.))
            selected.append(i)
            metrics[kind + "_" + tag] = dict(value=d[i], unit="noise sigma")
        # Stress both crossings at twice the nominal peak. Subtract the inferred
        # bias from the comparison by adding it to each modeled spectrum.
        shift = 2. * delta[:, selected].sum(axis=1)
        rows["stress"] = [list(events)[i] for i in selected]
        rows["median_ppm"] = [np.median(shift[g["d"] == det]) for det in (0, 1)]
        for mode, obs, table in zip(("means", "native"), (lo, hi), tables):
            q = rows["refits"][mode] = {}
            for gas in ("uniform", "noCO", "noCH4"):
                name = kind + "_" + gas
                ref = Fit.read(table, name)
                calc = forward(engine, reference[gas + "_f"])
                np.testing.assert_allclose(calc(ref.p), ref.y, rtol=0., atol=1.e-5)
                sol = fit(obs, lambda p: calc(p) + shift, ref.p, ref.free, name=mode + "_" + name)
                assert sol.status > 0
                q[gas] = dict(before=float(ref.cost), after=sol.cost, parameters=sol.p.tolist())
        output[kind] = rows
    dest.with_name("impact.json").write_text(json.dumps(output, indent=2))
    dest.write_text(json.dumps(dict(summary="Synthetic crossing sensitivity of conditional G395H information and gas omissions.", metrics=metrics)))


if __name__ == "__main__":
    run()
