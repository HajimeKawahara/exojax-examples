"""Inject the measured P7 spectrum into conditional eclipse light curves.

Use simultaneous residual blocks wholly before or wholly after the eclipse.
A block never crosses a clipped sample. The two sides share the original
fit and templates. They do not represent independent observed eclipses.
"""

import argparse
from functools import lru_cache
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np

import measure_rce_p7_geometry_2026_12_15 as geometry
from measure_rce_p7_geometry_2026_12_15 import ROOT, STUDY, inputs, pin, read, require, verify

LENGTHS = (6, 26, 78)
SIDES = ("before", "after")
DRAWS = 1024
SEED = 20261229


def blocks(eligible, length):
    """Enumerate allowed starting indices in the uncompressed series."""
    good = np.flatnonzero(np.convolve(eligible, np.ones(length), mode="valid") == length)
    require(len(good) > length, "Insufficient contiguous sources")
    return good


def prepare():
    obs, fit, d = inputs()
    p, f, j, archive = geometry.center(obs)
    for item in (__file__, STUDY/"observation.json", STUDY/"geometry.json", geometry.__file__):
        key = str(Path(item).resolve().relative_to(ROOT))
        require(archive.setdefault(key, pin(item)["sha256"]) == pin(item)["sha256"], "Changed source")
    candidate = Path(read(ROOT/"results/rce_wasp18b_final8_prior_plan.json")["observation"])
    raw = candidate.with_name("diagnostics.npz")
    require(obs.sha256 == read(STUDY/"observation.json")["external"], "Changed candidate")
    return obs, fit, d, p, f, j, archive, pin(raw)


def run(out, draws):
    obs, fit, data, p, f, jac, archive, diagnostics = prepare()
    recipe, center = obs.recipe, obs.summary["eclipse_center_bmjd_tdb"]
    index, time, keep = (data[k] for k in ("integration", "time_bmjd_tdb", "keep"))
    active = np.flatnonzero(keep)
    require(len(active) == 2652 and np.all(np.diff(index) == 1) and np.all(np.diff(active) == 1),
            "Unexpected gaps")
    masks, error, model, residual = (data[k][obs.row_indices] for k in ("mask", "error", "model", "residual"))
    white, noise = data["white_model"], data["white_error"]
    require(not masks[:, ~keep].any() and np.all(error[:, keep] > 0.) and np.all(noise[keep] > 0.),
            "Invalid masks or errors")
    weights = np.where(masks, 1./error**2, 0.)
    x, _, visible = fit.design_matrix(time, index, center, recipe)
    coef = np.linalg.lstsq(x[keep], model[:, keep].T, rcond=None)[0]
    np.testing.assert_allclose(coef[2]/coef[0], obs.fp_fs, atol=1.e-12, rtol=0.)
    # Only the eclipse amplitude changes. White timing uses its own
    # archived template because the reduction has a separate pixel set.
    coef[2] = f*coef[0]
    injected = (x@coef).T
    standardized = np.column_stack((data["white_residual"]/noise, (residual/error).T))
    ok = keep & masks.all(axis=0) & data["white_mask"] & (visible > .999)
    require(np.isfinite(standardized[ok]).all(), "Invalid residual library")
    pools = {"before": ok & (time < center), "after": ok & (time > center)}
    require(not (pools["before"] & pools["after"]).any(), "Overlapping source times")

    def measure(y, c):
        a = fit.design_matrix(time, index, c, recipe)[0]
        w = weights[:, keep]
        b = a[keep]
        normal = (w@(b[:, :, None]*b[:, None, :]).reshape(len(b), -1)).reshape(len(w), b.shape[1], -1)
        rhs = (w*y[:, keep])@b
        u = np.linalg.solve(normal, rhs[:, :, None])[:, :, 0]
        require(np.isfinite(u).all() and (u[:, 0] > 0.).all(), "Invalid injection fit")
        return u[:, 2]/u[:, 0]

    @lru_cache(maxsize=768)
    def basis(c):
        a = fit.design_matrix(time, index, c, recipe)[0][keep]/noise[keep, None]
        q, r = np.linalg.qr(a, mode="reduced")
        require(np.linalg.cond(r) < 1.e5, "Ill-conditioned timing design")
        return np.ascontiguousarray(q.T)

    def timing(curve):
        y = curve[keep]/noise[keep]

        def value(t, i, observed, sigma, mask, c, options, *, clip):
            require(not clip and mask is keep and options is recipe, "Unexpected timing rule")
            q = basis(c)
            diff = y-(y@q.T)@q
            return {"chi_squared": float(diff@diff)}

        with patch.object(fit, "fit_curve", value):
            return fit.fit_center(time, index, curve, noise, keep, recipe)

    def crosscheck(y, c, result):
        a = fit.design_matrix(time, index, c, recipe)[0]
        values = []
        for row, m, e in zip(y, masks, error, strict=True):
            u = np.linalg.lstsq(a[m]/e[m, None], row[m]/e[m], rcond=None)[0]
            values.append(u[2]/u[0])
        diff = np.max(abs((values-result)/obs.uncertainty))
        require(diff < 1.e-7, "Inaccurate binned injections")
        return float(diff)

    reference = measure(injected, center)
    require(np.max(abs((reference-f)/obs.uncertainty)) < 1.e-7, "Noiseless injection failed")
    require(timing(data["white_observed"]) == center and timing(white) == center,
            "Cannot reproduce timing reference")
    start = monotonic()
    results = {}
    checks = []
    for i, side in enumerate(SIDES):
        for length in LENGTHS:
            choices = blocks(pools[side], length)
            rng = np.random.default_rng([SEED, i, length])
            offsets = np.arange(length)
            count = (len(active)+length-1)//length
            rows = []
            for trial in range(draws):
                chosen = rng.choice(choices, size=count)
                ix = (chosen[:, None]+offsets).ravel()[:len(active)]
                require(pools[side][ix].all(), "Crossed a gap")
                z = standardized[ix]
                curve, y = white.copy(), injected.copy()
                curve[keep] += noise[keep]*z[:, 0]
                y[:, keep] += error[:, keep]*z[:, 1:].T
                c = timing(curve)
                fixed, refit = measure(y, center), measure(y, c)
                if trial in (0, draws-1):
                    native = fit.fit_center(time, index, curve, noise, keep, recipe)
                    require(c == native, "Different time from native search")
                    checks.append(dict(side=side, length=length, trial=trial, center=c,
                        fixed=crosscheck(y, center, fixed), refit=crosscheck(y, c, refit)))
                rows.append(np.r_[(c-center)*86400., fixed, refit])
                if (trial+1)%128 == 0:
                    print(round(monotonic()-start, 2), side, length, trial+1, flush=True)
            results[f"{side}_{length}"] = np.asarray(rows)
            results[f"{side}_{length}_starts"] = choices
    for key, digest in archive.items():
        verify(dict(path=ROOT/key, sha256=digest))
    verify(diagnostics)
    meta = dict(schema="exojax.injection-curves/1", archive=archive, diagnostics=diagnostics,
                external=obs.sha256, template_time=center, seed=SEED, draws=draws, checks=checks,
                wavelength_bins=len(f), white_template="archived white model", lengths=LENGTHS, sides=SIDES,
                spectrum=f.tolist(), jacobian=jac.tolist(), truth=p.tolist(), sigma=obs.uncertainty.tolist(),
                noiseless_sigma=float(np.max(abs((reference-f)/obs.uncertainty))))
    with out.open("xb") as stream:
        np.savez(stream, meta=json.dumps(meta, allow_nan=False), **results)
    print("completed", draws, len(checks), round(monotonic()-start, 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.output, 2 if args.smoke else DRAWS)
