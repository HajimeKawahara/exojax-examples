"""Use paired eclipse injections to check the fixed error models at the P8 tangent."""

import argparse
import json
from pathlib import Path

import numpy as np

import check_rce_p7_fixed_noise_2026_12_15 as fixed
import check_rce_p7_totality_2026_12_15 as held
from check_rce_p7_totality_2026_12_15 import (
    DRAWS, LENGTHS, ROOT, SIDES, STUDY, pin, prior, read, require, verify,
)


def inputs():
    design, visit, (rows, p, w, modes, bounds) = held.inputs()
    obs = visit[0]
    sources = [STUDY/(name+".json") for name in ("candidate_grids", "fixed_noise")]
    grids, noise = map(read, sources)
    require(grids["all_responses_verified"] and grids["parameters"] == p.tolist()
            and noise["observation"] == obs.sha256 and not design["overlap"], "Different candidate")
    with np.load(fixed.TOTALITY) as z:
        require(json.loads(str(z["design"])) == design, "Changed P7 residuals")
    archive = design["archive"]
    for data in (grids, noise):
        for key, sha in data["archive"].items():
            verify(dict(path=ROOT/key, sha256=sha))
            require(archive.setdefault(key, sha) == sha, "Changed source")
    for name in (__file__, held.__file__, fixed.__file__, prior.box_coverage.__file__, *sources):
        path = Path(name).resolve()
        key, sha = str(path.relative_to(ROOT)), pin(path)["sha256"]
        require(archive.setdefault(key, sha) == sha, "Conflicting checks")
    key, = (k for k in grids["archive"] if k.startswith("results/rce_p8_pressure_2026_12_15_122_")
            and k.endswith("_p7.npz"))
    with np.load(ROOT/key) as z:
        require(np.array_equal(z["parameters"][0], p) and np.array_equal(z["sigma"], obs.uncertainty)
                and np.array_equal(z["observed"], obs.fp_fs), "Different response or observations")
        design["p7"] = design["spectrum"]
        design["spectrum"] = z["prediction"][0].tolist()
        response = z["spectral_jacobian"]/obs.uncertainty[:, None]
    model = noise["tests"]["totality"]
    c = fixed.covariance(model["training"])
    np.testing.assert_allclose(c, fixed.train(rows, list(SIDES), modes)[0], atol=1.e-12, rtol=1.e-12)
    require(response.shape == w.shape == (121, 3) and np.isfinite(response).all()
            and str(fixed.TOTALITY.relative_to(ROOT)) in archive, "Missing paired control")
    return design, visit, (p, bounds, obs.uncertainty, w, response, c, model)


def intervals(fit, noise, covariance, response):
    p, bounds = fit[:2]
    proj, sd, _ = prior.local.projection(covariance, response)
    delta = noise@proj
    rank, summary = prior.test_intervals(p+delta, proj.T@covariance@proj, bounds, p)
    summary.update(scale=sd.tolist(), scatter_sd=np.std(delta/sd, axis=0, ddof=1).tolist())
    return prior.central(rank), summary


def review(path, design, fit, draws):
    _, _, sigma, w7, w8, common, model = fit
    source = pin(path)
    recipes = {"diagonal": np.eye(len(common)), "common": common}
    gaussian = np.random.default_rng(20270119).normal(size=(4096, len(sigma)))
    controls = {label: intervals(fit, gaussian@np.linalg.cholesky(c).T, c, w8)[1]
                for label, c in recipes.items()}
    results = []
    with np.load(path) as z, np.load(fixed.TOTALITY) as old:
        require(json.loads(str(z["design"])) == design, "Different injection plan")
        for n, expected in zip(LENGTHS, model["trials"], strict=True):
            data, ref = z[str(n)], old[str(n)][:draws]
            require(data.shape == ref.shape == (draws, 243) and np.isfinite(data).all()
                    and np.array_equal(data[:, 0], ref[:, 0]) and expected["length"] == n,
                    "Missing or unpaired timing fits")
            noise = (data[:, 122:]-design["spectrum"])/sigma
            control = (ref[:, 122:]-design["p7"])/sigma
            previous = intervals(fit, control, common, w7)[1]
            require(draws < DRAWS or previous["box_95"] == expected["intervals"]["box_95"],
                    "Changed reference coverage")
            a, b = [intervals(fit, noise, c, w8) for c in recipes.values()]
            gained, lost = (~a[0] & b[0]).sum(0), (a[0] & ~b[0]).sum(0)
            np.testing.assert_array_equal(gained-lost, b[0].sum(0)-a[0].sum(0))
            results.append(dict(length=n, p7=previous, diagonal=a[1], common=b[1],
                                gained=gained.tolist(), lost=lost.tolist(),
                                peak_change_sigma=float(np.max(abs(noise-control)))))
    verify(source)
    verify(design["diagnostics"])
    archive = dict(design["archive"])
    if draws == DRAWS:
        archive[str(path.resolve().relative_to(ROOT))] = source["sha256"]
    for key, sha in archive.items():
        verify(dict(path=ROOT/key, sha256=sha))
    return dict(schema="exojax.candidate-noise/1", archive=archive, draws=draws, results=results,
                injection=design["spectrum"], truth=fit[0].tolist(), layers=122, seed=design["seed"],
                held_out=design["totality"], overlap=design["overlap"], visits=1, controls=controls,
                gaussian_draws=len(gaussian), gaussian_seed=20270119, calibration_adopted=False,
                scope="Conditional 95 percent intervals at the corrected tangent with paired timing refits.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("measure", "review"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    require(bool(args.output) == (not args.smoke and args.mode == "review"), "Invalid output")
    plan, visit, fit = inputs()
    draws = 2 if args.smoke else DRAWS
    if args.mode == "measure":
        held.measure(plan, visit, draws, args.path)
    else:
        result = review(args.path, plan, fit, draws)
        if args.output:
            with args.output.open("x") as stream:
                print(json.dumps(result, allow_nan=False, sort_keys=True, indent=2), file=stream)
        print([(row["length"], row["common"]["box_95"]) for row in result["results"]])
