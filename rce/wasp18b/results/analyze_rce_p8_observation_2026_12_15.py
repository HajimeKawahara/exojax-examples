"""Conditional sensitivity of local diagonal fits to cross-bin correlations.

Reconstruct depth influence from the archived time series with fixed timing,
geometry and clipping. Keep the supplied marginal errors. Never invert an
estimated correlation or use these diagnostics in the sampling target.
"""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import numpy as np

from _rce_observation import load_emission_candidate
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, read, pin, require, verify


def influences(obs, timeseries):
    """One signed contribution per absolute integration to each depth ratio."""
    external = ROOT.parent / "ExoSpecDB/scripts/fit_wasp18b_emission.py"
    source = pin(external)
    require(source["sha256"] == obs.summary["provenance"]["script"]["sha256"], "Different reduction")
    spec = spec_from_file_location("eclipse", external)
    eclipse = module_from_spec(spec)
    spec.loader.exec_module(eclipse)
    index, time = (timeseries[k] for k in ("integration", "time_bmjd_tdb"))
    design, _, visibility = eclipse.design_matrix(time, index, obs.summary["eclipse_center_bmjd_tdb"], obs.recipe)
    np.testing.assert_allclose(visibility, timeseries["white_visibility"], rtol=0., atol=1.e-12)
    require(np.all(np.diff(index) == 1), "Preserve missing integrations as gaps")
    used, y, noise, residual = (timeseries[k] for k in ("mask", "observed", "error", "residual"))
    scores = np.zeros((len(obs.row_indices), len(index)))
    checks = []
    for i, j in enumerate(obs.row_indices):
        mask = used[j]
        require(mask.sum() == obs.table["n_used"][j] and np.all(noise[j, mask] > 0.), "Changed samples")
        std = noise[j, mask]
        x = design[mask] / std[:, None]
        response = np.linalg.pinv(x)
        np.testing.assert_allclose(response @ x, np.eye(x.shape[1]), atol=1.e-10)
        b = response @ (y[j, mask] / std)
        e = y[j, mask] - design[mask] @ b
        np.testing.assert_allclose(e, residual[j, mask], rtol=0., atol=1.e-12)
        depth = b[2]/b[0]
        influence = (response[2] - depth * response[0]) / b[0]
        chi = np.sum((e/std)**2)/(len(e)-len(b))
        beta = eclipse.red_noise_beta(e, index[mask], obs.recipe["red_noise_bin_sizes"])
        sigma = np.linalg.norm(influence) * np.sqrt(max(1., chi)) * beta
        scores[i, mask] = influence * (e/std)
        checks.append([depth-obs.fp_fs[i], sigma/obs.uncertainty[i]-1., beta-obs.table["red_noise_beta"][j]])
    worst = np.max(np.abs(checks), axis=0)
    require(np.all(worst < [1.e-12, 1.e-9, 1.e-9]) and np.max(abs(scores.sum(axis=1))) < 1.e-12,
            "Failed depth or uncertainty replay")
    return scores, dict(reduction=source, integrations=len(index), bins=len(scores),
                        maximum_absolute_depth_error=worst[0], maximum_relative_sigma_error=worst[1],
                        maximum_absolute_beta_error=worst[2])


def conditional(score, lag):
    """Bartlett lag weights, using uncompressed integration indices."""
    cov = score @ score.T
    for k in range(1, lag+1):
        block = score[:, k:] @ score[:, :-k].T
        cov += (1.-k/(lag+1)) * (block + block.T)
    window = np.ones(lag+1)/np.sqrt(lag+1)
    sums = np.array([np.convolve(row, window) for row in score])
    np.testing.assert_allclose(cov, sums @ sums.T, atol=1.e-20, rtol=1.e-10)
    scale = np.sqrt(np.diag(cov))
    corr = cov / np.outer(scale, scale)
    require(np.linalg.eigvalsh(corr)[0] > -1.e-10 and (scale > 0.).all(), "Invalid covariance")
    return corr, scale


def comparison():
    location = ROOT/"mceg/studies/wasp18b"
    inventory = read(location/"corrected.json")
    require(pin(location/"corrected.json")["sha256"] == "6b72c61cccfc195c9088ba3a3e7e91292ad45d5884c87851b66411101e0513da",
            "Changed December target")
    plan = ROOT/"results/rce_wasp18b_final8_prior_plan.json"
    candidate = Path(read(plan)["observation"])
    obs = load_emission_candidate(candidate)
    require(obs.sha256 == inventory["observation"] and len(obs.row_indices) == 121, "Observation changed")
    with np.load(candidate.with_name("diagnostics.npz")) as raw:
        scores, controls = influences(obs, raw)
    files = [Path(__file__), plan, ROOT/"examples/_rce_observation.py", location/"corrected.json",
             ROOT/"results/preflight_rce_wasp18b_p8_opacity_completion.py"]
    vectors = {}
    for label, key in (("a450", "a"), ("b482", "b")):
        name = f"results/rce_p8_corrected_checks_2026-12-06_{key}_spectrum.npz"
        files.append(verify(dict(path=ROOT/name, sha256=inventory["archive"][name])))
        with np.load(files[-1]) as data:
            require(np.array_equal(data["observed"], obs.fp_fs) and np.array_equal(data["sigma"], obs.uncertainty)
                    and np.array_equal(data["parameters"][0], inventory["parameters"]), "Different target")
            response = data["spectral_jacobian"]/obs.uncertainty[:, None]
        # Influence of one unit of standardized noise on the local diagonal
        # least-squares estimate. No prior or candidate residual enters here.
        influence = np.linalg.pinv(response)
        np.testing.assert_allclose(influence @ response, np.eye(3), atol=1.e-11)
        vectors[label] = influence / np.linalg.norm(influence, axis=1, keepdims=True)

    results = []
    for lag in [0, *obs.recipe["red_noise_bin_sizes"]]:
        correlation, scale = conditional(scores, lag)
        ratios = {}
        for label, u in vectors.items():
            # Keep the observed marginal errors. Only the correlation changes.
            variance = np.diag(u @ correlation @ u.T)
            # Check projected scores directly for all three parameter axes.
            _, projected = conditional(u @ (scores/scale[:, None]), lag)
            np.testing.assert_allclose(projected**2, variance, atol=1.e-12, rtol=1.e-12)
            ratios[label] = np.sqrt(variance).tolist()
        eigen = np.linalg.eigvalsh(correlation)
        results.append(dict(lag=lag, average_adjacent_correlation=float(np.diag(correlation, 1).mean()),
            correlation_eigenvalue_range=eigen[[0,-1]].tolist(), median_unscaled_error_ratio=float(
                np.median(scale/obs.uncertainty)), estimator_sd_ratios=ratios))
    return dict(schema="exojax.observation-sensitivity/1",
        archive={str(p.relative_to(ROOT)): pin(p)["sha256"] for p in files},
        external=obs.sha256, controls=controls, model_sha256=inventory["model_sha256"],
        parameter_order=["log10_metallicity", "carbon_to_oxygen", "log_irradiation"],
        parameters=inventory["parameters"], conditional_correlation=results,
        scope="Fixed geometry, timing, masks and weights. Local diagonal least squares with the supplied bin errors.",
        covariance_adopted=False, observed_fit=False, posterior_estimated=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    record = comparison()
    if args.output:
        with args.output.open("x") as stream:
            print(json.dumps(record, sort_keys=True, indent=2, allow_nan=False), file=stream)
    for row in record["conditional_correlation"]:
        print(row["lag"], row["estimator_sd_ratios"])
