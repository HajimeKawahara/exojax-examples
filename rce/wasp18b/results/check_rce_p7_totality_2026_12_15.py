"""Test three fixed error prescriptions on residuals from eclipse totality.

All recipes use only out-of-eclipse injections. Each simulated exposure
uses the same source integration for the 121 bins and the white light.
The original fit, clipping masks and templates are shared across all pools.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import analyze_rce_p7_injections_2026_12_15 as prior
from analyze_rce_p7_injections_2026_12_15 import (
    ROOT, STUDY, DRAWS, LENGTHS, SIDES, pin, read, require, trial, verify,
)

SOURCE = ROOT/"results/rce_p7_injections_2026_12_15.npz"
SEED = 20270112


def inputs():
    header, archive, rows, _, p, w, modes, bounds = prior.load(SOURCE)
    old = read(STUDY/"injections.json")
    require(old["archive"] == archive and old["draws"] == DRAWS and old["seed"] == header["seed"],
            "Changed training curves")
    for path in (__file__, prior.__file__, STUDY/"injections.json"):
        archive[str(Path(path).resolve().relative_to(ROOT))] = pin(path)["sha256"]
    obs, fit, d, _, f, _, _, diagnostics = trial.prepare()
    verify(diagnostics)
    keep, time, vis = (d[k] for k in ("keep", "time_bmjd_tdb", "white_visibility"))
    active = np.flatnonzero(keep)
    require(len(active) == 2652 and np.all(np.diff(d["integration"][active]) == 1), "Incomplete visit")
    valid = keep & d["white_mask"] & d["mask"][obs.row_indices].all(axis=0)
    center = header["template_time"]
    masks = [valid & (vis > .999) & s for s in (time < center, time > center)]
    test = valid & (vis == 0.)
    require(not np.any(test & (masks[0] | masks[1])), "Overlapping exposure pools")
    starts = {str(n): trial.blocks(test, n) for n in LENGTHS}
    for n in LENGTHS:
        np.testing.assert_array_equal(starts[str(n)], np.flatnonzero(
            np.lib.stride_tricks.sliding_window_view(test, n).all(axis=1)))
    design = dict(archive=archive, seed=SEED, lengths=list(LENGTHS), spectrum=f.tolist(),
                  diagnostics=diagnostics, center=center, totality=int(test.sum()),
                  starts={k: x.tolist() for k, x in starts.items()}, overlap=0)
    return design, (obs, fit, d), (rows, p, w, modes, bounds)


def measure(design, visit, draws, path):
    obs, fit, d = visit
    time, index, keep, white, noise = (d[k] for k in (
        "time_bmjd_tdb", "integration", "keep", "white_model", "white_error"))
    masks, error, model, residual = (d[k][obs.row_indices] for k in ("mask", "error", "model", "residual"))
    center, f = design["center"], np.array(design["spectrum"])
    matrix = fit.design_matrix(time, index, center, obs.recipe)[0]
    coefs = np.linalg.lstsq(matrix[keep], model[:, keep].T, rcond=None)[0]
    np.testing.assert_allclose(coefs[2]/coefs[0], obs.fp_fs, atol=1.e-12, rtol=0.)
    coefs[2] = f*coefs[0]
    template = (matrix@coefs).T
    z = np.column_stack((d["white_residual"]/noise, (residual/error).T))

    def estimate(y, c, check):
        x = fit.design_matrix(time, index, c, obs.recipe)[0]
        result = []
        for y0, e, m in zip(y, error, masks, strict=True):
            a, _, rank, sv = np.linalg.lstsq(x[m]/e[m, None], y0[m]/e[m], rcond=None)
            require(a[0] > 0 and rank == len(a) and sv[0] < 1.e9*sv[-1], "Invalid eclipse fit")
            result.append(a[2]/a[0])
        if check:
            ref = [fit.fit_curve(time, index, y0, e, m, c, obs.recipe, clip=False)["fp_fs"]
                   for y0, e, m in zip(y, error, masks, strict=True)]
            require(max(abs((np.asarray(result)-ref)/obs.uncertainty)) < 1.e-7, "Different native depths")
        return np.asarray(result)

    require(max(abs((estimate(template, center, False)-f)/obs.uncertainty)) < 1.e-7, "Changed target")
    samples = {}
    for n in LENGTHS:
        rng = np.random.default_rng([SEED, n])
        records = []
        for k in range(draws):
            block = rng.choice(design["starts"][str(n)], size=int(keep.sum())//n)
            ix = (block[:, None]+np.arange(n)).ravel()
            require(len(ix) == int(keep.sum()) and np.all(d["white_visibility"][ix] == 0.),
                    "Invalid residual block")
            curve, y = white.copy(), template.copy()
            curve[keep] += noise[keep]*z[ix, 0]
            y[:, keep] += error[:, keep]*z[ix, 1:].T
            t = fit.fit_center(time, index, curve, noise, keep, obs.recipe)
            check = k in (0, draws-1)
            records.append(np.r_[t, estimate(y, center, check), estimate(y, t, check)])
            if (k+1) % 128 == 0:
                print(n, k+1, flush=True)
        samples[str(n)] = np.asarray(records)
    with path.open("xb") as out:
        np.savez(out, design=json.dumps(design, allow_nan=False), **samples)


def review(design, fit, path, draws):
    rows, p, w, modes, bounds = fit
    f = np.array(design["spectrum"])
    basis = np.linalg.qr(w, mode="reduced")[0]
    results = []
    mark = pin(path)
    with np.load(path, allow_pickle=False) as z, np.load(SOURCE, allow_pickle=False) as original:
        require(json.loads(str(z["design"])) == design, "Changed totality controls")
        sigma = np.asarray(json.loads(str(original["meta"]))["sigma"])
        for n in LENGTHS:
            raw = z[str(n)]
            require(raw.shape == (draws, 243) and np.isfinite(raw).all(), "Invalid holdout")
            for i, label in enumerate(("fixed", "refitted"), 1):
                # Center each pool separately and give the two sides equal weight.
                train = np.vstack([r-r.mean(axis=0) for r in (rows[s, n][i] for s in SIDES)])
                train /= np.sqrt(2*(DRAWS-1))
                obs = (raw[:, 1+121*(i-1):1+121*i]-f)/sigma
                recipes = prior.local.recipes(train, modes)
                recipes.pop("half_empirical")
                recipes["three_scores"] = prior.local.recipes(train, basis)["two_modes"]
                checks = {key: prior.diagnostic(w, c, obs, p, bounds) for key, c in recipes.items()}
                results.append(dict(length=n, timing=label, trials=checks,
                                    time_sd_s=float(np.std(raw[:, 0], ddof=1)*86400)))
    verify(mark)
    archive = {**design["archive"], str(path.resolve().relative_to(ROOT)): mark["sha256"]}
    return dict(schema="exojax.totality/1", archive=archive, draws=draws, results=results,
                seed=SEED, starts={k: len(v) for k, v in design["starts"].items()},
                held_out=design["totality"], overlap=design["overlap"], visits=1,
                truth=p.tolist(), masks_fixed=True, likelihood_changed=False,
                scope="Conditional injections on the P7 tangent with disjoint residual pools from the same fit.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "measure", "review"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    layout, signals, model = inputs()
    count = 2 if args.smoke else DRAWS
    if args.mode == "plan":
        print(layout["totality"], [len(v) for v in layout["starts"].values()])
    elif args.mode == "measure":
        measure(layout, signals, count, args.path)
    else:
        result = review(layout, model, args.path, count)
        if args.output:
            require(not args.smoke, "Do not publish a partial control")
            with args.output.open("x") as stream:
                print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=stream)
        print(result["draws"], len(result["results"]))
