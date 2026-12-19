"""Check conditional interval coverage on simultaneous eclipse injections.

Fit covariance recipes to one baseline, test on the opposite baseline.
Use the original 121 marginal errors to define all relative flux units.
A separate linear prior simulation checks the interval calculation.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import analyze_rce_p8_correlation_2026_12_15 as local
import box_coverage
import measure_rce_p7_injections_2026_12_15 as trial
from measure_rce_p7_injections_2026_12_15 import (
    ROOT, STUDY, DRAWS, LENGTHS, SIDES, pin, read, require, verify,
)

SEED = 20270107
N = 4096


def central(rank):
    return ((rank >= .025) & (rank <= .975))


def test_intervals(mean, cov, bounds, truth):
    """Recheck membership after raising integration order."""
    args = mean, cov, *bounds, truth
    first, a = box_coverage.marginal_cdf(*args, order=48)
    second, b = box_coverage.marginal_cdf(*args, order=64)
    error = max(np.max(abs(first-second)), np.max(abs(a-b)))
    require(error < 1.e-7 and np.array_equal(central(a), central(b)), "Unresolved interval")
    return b, dict(minimum_mass=float(min(second)), maximum_change=float(error),
                   box_95=central(b).mean(axis=0).tolist(), median_cdf=np.median(b, axis=0).tolist())


def diagnostic(w, corr, noise, p, bounds):
    proj, scale, _ = local.projection(corr, w)
    cov = proj.T@corr@proj
    delta = noise@proj
    z = delta/scale
    _, result = test_intervals(p+delta, cov, bounds, p)
    return dict(result, unbounded_95=np.mean(abs(z) <= local.LIMIT, axis=0).tolist(),
                scale=scale.tolist(), bias_sd=z.mean(axis=0).tolist(),
                scatter_sd=z.std(axis=0, ddof=1).tolist())


def reference(w, p, bounds):
    """Simulate fresh noise for known Gaussian controls, conditional on the linear response."""
    rng = np.random.default_rng(SEED)
    truth = rng.uniform(*bounds, size=(N, 3))
    z = rng.normal(size=(N, len(w)))
    identity = np.eye(len(w))
    proj, sd, _ = local.projection(identity, w)
    # Uniformly distributed inputs test the original prior over the entire box.
    change = (truth-p)@w.T+z
    means = p+change@proj
    np.testing.assert_allclose(means, truth+z@proj, atol=1.e-12, rtol=0.)
    rank, broad = test_intervals(means, proj.T@proj, bounds, truth)
    _, coarse = box_coverage.marginal_cdf(means, proj.T@proj, *bounds, truth, order=32)
    broad["coarse_error"] = float(np.max(abs(coarse-rank)))
    broad["coarse_changed"] = int(np.sum(central(coarse) != central(rank)))
    hist = [np.histogram(r, bins=np.linspace(0., 1., 11))[0] for r in rank.T]
    require(np.max(abs(np.array(hist)/N-.1)) < 5.*np.sqrt(.09/N)
            and np.max(abs(np.array(broad["box_95"])-.95)) < 5.*np.sqrt(.0475/N),
            "Gaussian prior calibration failed")
    fixed = diagnostic(w, identity, rng.normal(size=z.shape), p, bounds)
    require(np.max(abs(np.array(fixed["unbounded_95"])-.95)) < 5.*np.sqrt(.0475/N),
            "Gaussian control failed")
    return dict(seed=SEED, draws=N, prior=broad, histograms=np.asarray(hist).tolist(), fixed=fixed)


def load(path):
    before = pin(path)
    obs, fit, d, p, f, j, archive, diagnostics = trial.prepare()
    center = obs.summary["eclipse_center_bmjd_tdb"]
    time, vis = d["time_bmjd_tdb"], d["white_visibility"]
    valid = d["keep"] & d["white_mask"] & d["mask"][obs.row_indices].all(axis=0) & (vis > .999)
    rows, counts = {}, {}
    with np.load(path, allow_pickle=False) as data:
        header = json.loads(str(data["meta"]))
        require(header["archive"] == archive and header["diagnostics"] == diagnostics
                and header["external"] == obs.sha256 and header["template_time"] == center
                and header["draws"] == DRAWS and header["seed"] == trial.SEED
                and header["lengths"] == list(LENGTHS) and header["sides"] == list(SIDES)
                and header["noiseless_sigma"] < 1.e-7, "Changed injection design")
        for k, a in zip(("truth", "spectrum", "jacobian", "sigma"), (p, f, j, obs.uncertainty), strict=True):
            np.testing.assert_array_equal(header[k], a)
        for side in SIDES:
            for length in LENGTHS:
                key = f"{side}_{length}"
                keep = valid & ((time < center) if side == "before" else (time > center))
                starts = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(keep, length).all(axis=1))
                np.testing.assert_array_equal(data[key+"_starts"], starts)
                counts[key] = len(starts)
                a = data[key]
                require(a.shape == (DRAWS, 243) and np.isfinite(a).all(), "Invalid spectral trial")
                checks = [t for t in header["checks"] if t["side"] == side and t["length"] == length]
                require([c["trial"] for c in checks] == [0, DRAWS-1] and all(
                    max(c["fixed"], c["refit"]) < 1.e-7 and
                    a[c["trial"], 0] == (c["center"]-center)*86400. for c in checks), "Unverified timing")
                rows[side, length] = (a[:, 0], (a[:, 1:122]-f)/obs.uncertainty,
                                     (a[:, 122:]-f)/obs.uncertainty)
    verify(before)
    for file in (path, __file__, local.__file__, box_coverage.__file__):
        archive[str(Path(file).resolve().relative_to(ROOT))] = pin(file)["sha256"]
    baseline = read(STUDY/"geometry.json")
    bounds = np.array(baseline["prior_lower"]), np.array(baseline["prior_upper"])
    weights = j/obs.uncertainty[:, None]
    np.testing.assert_allclose(np.linalg.inv(weights.T@weights), baseline["rows"][0]["unconstrained_covariance"],
                               rtol=1.e-10)
    modes = np.linalg.qr(np.column_stack((1./obs.uncertainty, f/obs.uncertainty)), mode="reduced")[0]
    return header, archive, rows, counts, p, weights, modes, bounds


def analyze(path):
    config, archive, rows, counts, p, w, modes, bounds = load(path)
    control = reference(w, p, bounds)
    print("reference", control["prior"]["box_95"], control["fixed"]["box_95"], flush=True)
    samples = []
    for i, side in enumerate(SIDES):
        for length in LENGTHS:
            group = rows[side, length]
            other = SIDES[1-i]
            for index, name in enumerate(("fixed", "refitted"), 1):
                train = rows[other, length][index]
                train = (train-train.mean(axis=0))/np.sqrt(len(train)-1.)
                tests = {key: diagnostic(w, cov, group[index], p, bounds)
                         for key, cov in local.recipes(train, modes).items()}
                samples.append(dict(test=side, training=other, length=length, timing=name,
                    time_sd_s=float(group[0].std(ddof=1)), trials=tests))
                print(side, length, name, [round(t["box_95"][2], 4) for t in tests.values()], flush=True)
    return dict(schema="exojax.rce-injection-check/1", archive=archive,
                source=config["external"], diagnostics=config["diagnostics"], truth=p.tolist(),
                draws=DRAWS, seed=config["seed"], available_starts=counts, exposure_checks=config["checks"],
                noiseless_sigma=config["noiseless_sigma"], control=control, samples=samples,
                limits="Both residual pools use a single visit and its fitted templates. Common eclipse depth is held fixed for white timing. Intervals use the local linear response only.",
                scope="Simulated injections with the 121 candidate masks, fixed geometry and known P7 depths. Separate prior and fixed-input normal controls.",
                new_eclipses=0, calibration_adopted=False, changed_likelihood=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = analyze(args.source)
    if args.output:
        with args.output.open("x") as f:
            print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False), file=f)
