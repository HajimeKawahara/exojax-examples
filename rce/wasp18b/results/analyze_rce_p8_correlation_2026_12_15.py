"""Cross-check local conditional errors under three fixed covariance recipes.

All coordinates are whitened by the supplied error vector first. Both
nuisance directions use the physical reference spectrum and are fixed before
splitting the residuals. A common offset and a multiplicative normalization
can affect the inferred irradiation differently from spectral line contrasts.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import analyze_rce_p8_timing_2026_12_15 as timing
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify


SOURCE = ROOT / "mceg/studies/wasp18b/timing.json"
N = 16384
LIMIT = 1.959963984540054


def recipes(x, modes):
    eye = np.eye(x.shape[1])
    v = x@modes
    e, a = np.linalg.eigh(v.T@v)
    # Add only the positive excess variance in the two nominated directions.
    low = modes @ a * np.sqrt(np.maximum(e-1., 0.))
    return {"diagonal": eye, "two_modes": eye + low@low.T, "half_empirical": .5*(eye + x.T@x)}


def projection(c, w):
    """Cross-check the Gaussian solution using square-root least squares."""
    p = np.linalg.solve(c, w)
    v = np.linalg.inv(w.T@p)
    b = p@v
    np.testing.assert_allclose(w.T@b, np.eye(3), atol=1.e-10)
    np.testing.assert_allclose(b.T@c@b, v, atol=1.e-12, rtol=1.e-10)
    chol = np.linalg.cholesky(c)
    explicit = np.linalg.pinv(np.linalg.solve(chol, w))
    np.testing.assert_allclose(chol.T@b, explicit.T, atol=1.e-12, rtol=1.e-10)
    return b, np.sqrt(v.diagonal()), chol


def compare(w, modes, x, length, k, diagonal):
    # Reproduce the original two halves, group signs and diagonal statistic.
    def basis(b):
        return (b-b.mean(axis=0))*np.sqrt((len(x)-1.)/(len(b)-1.))

    train, held = basis(x[k::2]), basis(x[1-k::2])
    rng = np.random.default_rng(timing.SEED+2*length+k)
    signs = rng.choice([-1., 1.], size=(timing.DRAWS, len(held)))
    gaussian = rng.normal(size=(N, 3))
    trials = {}
    for name, c in recipes(train, modes).items():
        b, sd, chol = projection(c, w)
        # Independent Gaussian calibration. Generate in the exact projected
        # distribution, then verify the full flux-space solve on a small subset.
        v = b.T@c@b
        samples = gaussian @ np.linalg.cholesky(v).T
        normal = np.mean(abs(samples) <= LIMIT*sd, axis=0)
        require(np.all(abs(normal-.95) < 6*np.sqrt(.95*.05/N)), "Normal calibration error")
        injected = rng.normal(size=(32, 3))*sd
        eps = rng.normal(size=(len(injected), len(c)))
        sim = injected@w.T + eps@chol.T
        direct = np.linalg.lstsq(np.linalg.solve(chol, w), np.linalg.solve(chol, sim.T), rcond=None)[0].T
        np.testing.assert_allclose(direct, sim@b, atol=1.e-12, rtol=1.e-10)
        np.testing.assert_allclose(sim@b-injected, eps@(chol.T@b), atol=1.e-12, rtol=1.e-10)
        changes = held@b
        draws = signs@changes
        coverage = np.mean(abs(draws) <= LIMIT*sd, axis=0)
        scatter = np.linalg.norm(changes, axis=0)/sd
        if name == "diagonal":
            np.testing.assert_allclose(scatter, diagonal["injected_sd"], atol=1.e-11)
            np.testing.assert_array_equal(coverage, diagonal["diagonal_95"])
        trials[name] = dict(conditional_sd=sd.tolist(), gaussian_95=normal.tolist(),
            held_out_sd_over_conditional=scatter.tolist(), held_out_95=coverage.tolist(),
            maximum_whitened_eigenvalue=float(np.linalg.eigvalsh(c)[-1]))
    return dict(length=length, training_parity=k, calibration_groups=len(train),
                test_groups=len(held), trials=trials)


def analyze():
    ref = read(SOURCE)
    archive = {**ref["archive"], **{str(Path(p).resolve().relative_to(ROOT)):pin(p)["sha256"]
                                    for p in (__file__, SOURCE)}}
    for file, sha in archive.items():
        verify(dict(path=ROOT/file, sha256=sha))
    data = read(timing.SOURCE)
    sigma = np.asarray(data["sigma"])
    require(data["external"] == ref["external"] and ref["trials_per_fold"] == timing.DRAWS
            and ref["seed"] == timing.SEED, "Mismatched residual analysis")
    results = {}
    for branch, label in [("a", "a450"), ("b", "b482")]:
        path = f"results/rce_p8_corrected_checks_2026-12-06_{branch}_spectrum.npz"
        with np.load(verify(dict(path=ROOT/path, sha256=archive[path]))) as z:
            np.testing.assert_array_equal(sigma, z["sigma"])
            w = z["spectral_jacobian"]/sigma[:,None]
            f = z["prediction"][0]
        modes = np.linalg.qr(np.column_stack((1./sigma, f/sigma)), mode="reduced")[0]
        rows = []
        for case, control in zip(data["rows"], ref["response"], strict=True):
            length = case["length"]
            require(length == control["length"], "Wrong group duration")
            changes = timing.jackknife(case["refitted"])/sigma
            checks = control["profiles"][label]["split_checks"]
            for k in (0, 1):
                rows.append(compare(w, modes, changes, length, k, checks[k]))
        results[label] = rows
    return dict(schema="exojax.correlation/1", archive=archive, external=ref["external"],
                model_sha256=ref["model_sha256"], parameter_order=ref["parameter_order"],
                seed=timing.SEED, paired_sign_draws=timing.DRAWS, independent_normal_draws=N,
                responses=results, scope="Local linear responses with no prior truncation. Two candidate spectra.",
                limits="Alternating deletions share one eclipse, its fitted baseline and spectral masks.",
                adopted=False, physical_target_changed=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = analyze()
    if args.output:
        with args.output.open("x") as fp:
            print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False), file=fp)
    for name, rows in out["responses"].items():
        for mode in rows[0]["trials"]:
            c = np.array([r["trials"][mode]["held_out_95"] for r in rows])
            print(name, mode, c.min(axis=0), c.max(axis=0))
