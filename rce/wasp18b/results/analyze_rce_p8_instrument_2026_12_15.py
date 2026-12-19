"""Repeat the P7 response trials at measured P8 equilibria and their stencils."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

import analyze_rce_p8_energy_2026_12_15 as receipt
import measure_rce_p8_resolved_2026_12_15 as saved
from measure_rce_p8_resolved_2026_12_15 import ROOT, pin, read, require, verify
from _rce_observation import load_emission_candidate


REFERENCE = ROOT/"results/rce_wasp18b_final8_spectral_audit.json"
MANIFEST = ROOT/"results/rce_wasp18b_final8_manifest.json"
SPECTRUM = ROOT/"results/rce_wasp18b_final8_spectrum.npz"
PLAN = ROOT/"results/rce_wasp18b_final8_prior_plan.json"
PREFIX = "results/rce_p8_transition_2026_12_15_2"
CONSTANT = (400, 500, 700, 1000, 1600)
WIDTHS = (1.8, 2.0)


def instruments(pixels):
    for r in CONSTANT:
        yield f"R{r}", float(r)
    for width in WIDTHS:
        yield f"nm{width}", 1.e7/(pixels*width)


def anchor():
    """Use the independent October reduction at all seven response settings."""
    manifest, audit = read(MANIFEST), read(REFERENCE)
    star = manifest["files"][manifest["stellar"]["asset"]]
    obs = load_emission_candidate(read(PLAN)["observation"])
    selected = np.any(obs.W, axis=0)
    operator = dict(pixels=1.e4/obs.input_wavelength_um[selected], weights=obs.W[:, selected],
                    area=np.asarray(float(obs.recipe["radius_ratio"])**2))
    with np.load(verify(star)) as z:
        operator.update(star_nu=z["nu_cm1"], star_flux=z["surface_flux_per_cm1"])
    with np.load(SPECTRUM) as z:
        operator.update(nu=z["nu_cm1"], spectra=z["planet_upward_flux_per_cm1"][None],
                        tangents=z["planet_upward_flux_per_cm1"][None])
    recorded = audit["response"]
    settings = recorded["sigma_budget"]
    require(audit["success"] and settings["max_sigma_strictly_below"] == .1
            and settings["weighted_norm_strictly_below"] == .3, "Changed response budget")
    reference = [*recorded["gaussian_trials"], *recorded["wavelength_width_trials"]]
    errors = {}
    for (name, r), ref in zip(instruments(operator["pixels"]), reference, strict=True):
        if name.startswith("R"):
            require(r == ref["resolving_power"], "Changed trial order")
        else:
            require(float(name[2:]) == ref["wavelength_fwhm_nm"], "Changed resolution")
            np.testing.assert_allclose([r.min(), r.max()], ref["resolving_power_range"], rtol=1.e-12)
        f, j = saved.replay(operator, r)
        np.testing.assert_array_equal(f[0], j[:, 0])
        errors[name] = float(np.max(abs(f[0]-ref["prediction"])/obs.uncertainty))
    require(max(errors.values()) < 1.e-6, "Failed October replay")
    del operator["tangents"], operator["spectra"]
    return operator, obs, dict(replay=errors, observation=obs.sha256, stellar=star)


def compare_spectra(left, right, sigma):
    d = abs(left-right)/sigma
    return dict(max_sigma=float(d.max()), norm=float(np.linalg.norm(d)),
                passed=bool(d.max() < .1 and np.linalg.norm(d) < .3))


def compare(data, baseline, obs, direction):
    sigma, y = obs.uncertainty, obs.fp_fs
    rows, estimates = {}, {}
    ref = baseline["prediction"][0]
    matrix = baseline["spectral_jacobian"]/sigma[:, None]
    projector = np.linalg.pinv(matrix)
    for name, r in instruments(data["pixels"]):
        f, jac = saved.replay(data, r)
        require(f.shape == (6, 121) and jac.shape == (121, 3), "Different spectral design")
        j = jac/sigma[:, None]
        delta = (f[0]-ref)/sigma
        from_reference = compare_spectra(f[0], ref, sigma)
        anchor_delta = compare_spectra(f[-1], baseline["anchor_prediction"], sigma)
        check = saved.dense.compare_spectrum(f[:-1], jac, y, sigma, f[-1], direction)
        controls = [v for a in check for v in a["checks"]]
        drift = (j-matrix).T@((y-ref)/sigma)-j.T@delta
        np.testing.assert_allclose(drift, j.T@((y-f[0])/sigma)-matrix.T@((y-ref)/sigma),
                                   atol=1.e-9, rtol=1.e-9)
        bias = projector@delta/np.linalg.norm(projector, axis=1)
        if name == "R700":
            require(max(from_reference["max_sigma"], anchor_delta["max_sigma"],
                        np.max(abs(matrix-j))) < 1.e-6, "Default instrument changed")
        estimates[name] = f[0]
        rows[name] = dict(center=from_reference, anchor=anchor_delta,
            largest_normalized_fd=max(v["normalized_error"] for v in controls),
            largest_spectral_fd=max(v["weighted_relative_error"] for v in controls),
            gradients_verified=all(v["passed"] for v in controls),
            relative_column_changes=(np.linalg.norm(j-matrix, axis=0)/np.linalg.norm(matrix, axis=0)).tolist(),
            expected_shift_in_local_se=bias.tolist(), diagnostic_score_change=drift.tolist())
    pairs = {a+"_"+b: compare_spectra(estimates[a], estimates[b], sigma) for a, b in
             itertools.combinations([f"R{r}" for r in CONSTANT], 2)}
    return dict(profiles=rows, constant_resolution_pairs=pairs)


def evaluate():
    operator, obs, initial = anchor()
    archive = {}
    for f in [__file__, REFERENCE, SPECTRUM, PLAN, MANIFEST, receipt.__file__, *saved.FILES,
              ROOT/(PREFIX+"_plan.json")]:
        archive[str(Path(f).resolve().relative_to(ROOT))] = pin(f)["sha256"]
    profiles = {}
    for name in ("a", "b"):
        source, review = receipt.paired(PREFIX, name, archive)
        root, physical = receipt.paired(PREFIX, name+"_root", archive)
        actual = saved.audit_spectrum(source)
        report = read(source)
        require(physical["root_verified"] and pin(root) == report["root"] and actual["physical_response_verified"]
                and all(review[k] == value for k, value in actual.items()), "Changed spectrum audit")
        for item in [report["measurements"], report["resolved_inputs"]]:
            archive[str(verify(item).relative_to(ROOT))] = item["sha256"]
        with np.load(verify(report["resolved_inputs"])) as z, np.load(verify(report["measurements"])) as base:
            for k, expected in operator.items():
                require(np.array_equal(z[k], expected), "Instrument mismatch at "+k)
            require(np.array_equal(base["sigma"], obs.uncertainty)
                    and np.array_equal(base["observed"], obs.fp_fs), "Different errors or data")
            results = compare(dict(z), base, obs, np.asarray(report["direction"]))
            profiles[name] = dict(results, model=report["model_fingerprint"]["sha256"],
                                  parameters=base["parameters"][0].tolist(), layers=base["temperature_K"].shape[1]-1)
    return dict(schema="exojax.p8-instrument/1", archive=archive, control=initial, branches=profiles,
                calibrated_line_spread_function=False, likelihood_changed=False, posterior=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.control:
        print(anchor()[2]["replay"])
    else:
        result = evaluate()
        if args.output:
            with args.output.open("x") as f:
                print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=f)
        for name, item in result["branches"].items():
            print(name, [(k, r["center"]["norm"], r["gradients_verified"]) for k,r in item["profiles"].items()])
