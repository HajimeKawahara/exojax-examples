"""Recheck the frozen December RCE results without loading opacity tables.

Run with JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu. The archive is local. The
portable output contains summaries and file identities, excluding raw data.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from likelihood import log_likelihood


ROOT = Path(__file__).resolve().parents[2]
SUMMARY = "results/rce_p8_corrected_checks_2026-12-06_summary.json"
RECOVERY = "results/rce_p8_corrected_recovery_2026-12-06_v5_analysis.json"
CONFIG = "results/rce_wasp18b_final8_prior_diagnostic.json"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def replay():
    pins = {
        SUMMARY: "81a0d63c847a3196ad8fd49d9ce7410f25d388998893b89303306d00b1fdaca6",
        CONFIG: "962c6c8cb11800b2d16c24697ed55920d355a694cc5aa2cf183cbcaf43d6c46d",
    }

    def check(key):
        if isinstance(key, dict):
            name = Path(key["path"]).relative_to(ROOT).as_posix()
            require(pins.setdefault(name, key["sha256"]) == key["sha256"], name)
        else:
            name = key
        path = ROOT / name
        require(sha256(path.read_bytes()).hexdigest() == pins[name], name)
        return path

    def read(key):
        return json.loads(check(key).read_text())

    require(jax.config.x64_enabled, "Use float64 for the response checks")
    summary = read(SUMMARY)
    for item in summary["inputs"]:
        check(item)
    recovery = read(RECOVERY)
    for item in recovery["inputs"]:
        check(item)
    config = read(CONFIG)["configuration"]
    model = summary["model_fingerprint"]
    require(summary["all_evidence_audits_passed"] and model == recovery["model_fingerprint"],
            "Incomplete audit or different correction model")
    runs = {r["name"]: r["result"] for r in summary["tasks"]}
    grid = read(runs["grid"])
    y = np.asarray(grid["observation"]["observed"])
    sigma = np.asarray(grid["uncertainty"])
    pred = np.asarray(grid["predictions"])
    require(y.shape == sigma.shape == (121,) and np.all(sigma > 0)
            and pred.shape == (6, 121), "Unexpected grid or noise")
    logp = np.asarray(log_likelihood(pred, y, sigma))
    np.testing.assert_allclose(logp, [s["log_likelihood"] for s in summary["observed_grid_statistics"]],
                               atol=1e-9, rtol=0)
    roots = []
    for r, value in zip(summary["roots"], logp, strict=True):
        run, audit = read(r["source"]), read(r["audit"])
        require(run["model_fingerprint"] == model and run["native_equilibrium_verified"]
                and audit["evidence_audit_passed"] and run["minimum_complementarity_margin"] > 1
                and run["maximum_native_scaled_residual"] <= 1 and run["independent_flux_error_cgs"] <= .1,
                "Require independently checked equilibrium")
        roots.append(dict(branch=r["branch"], layers=r["layers"], log_likelihood=float(value),
                          maximum_scaled_residual=run["maximum_native_scaled_residual"],
                          margin=run["minimum_complementarity_margin"],
                          independent_flux_error_cgs=run["independent_flux_error_cgs"]))
    gradients = []
    for row in summary["gradients"]:
        branch = row["branch"]
        g = read(runs[branch + "_gradient"])
        s = read(runs[branch + "_spectrum"])
        require(g["model_fingerprint"] == s["model_fingerprint"] == model
                and row["all_probe_roots_certified"] and row["all_masks_unchanged"]
                and row["all_local_gradients_verified"], "Unverified derivatives")
        for key in ("temperature_matrix", "implicit_measurements", "probe_measurements"):
            check(g[key])
        with np.load(check(s["measurements"])) as z:
            p, f, jac = (z[k] for k in ("parameters", "prediction", "spectral_jacobian"))
            np.testing.assert_array_equal(y, z["observed"])
            np.testing.assert_array_equal(sigma, z["sigma"])
        require(f.shape == (17, 121) and jac.shape == (121, 3), "Unexpected response dimensions")
        score = jax.grad(lambda dp: log_likelihood(f[0] + jac @ dp, y, sigma))(jnp.zeros(3))
        np.testing.assert_allclose(score, row["log_likelihood_gradient"], rtol=1e-11)
        values = np.asarray(log_likelihood(f, y, sigma))
        # The sixteen off-centre spectra use independently corrected states.
        for i in range(1, len(p), 2):
            step = p[i+1] - p[i]
            np.testing.assert_allclose(p[i+1] + p[i], 2*p[0], atol=1e-14, rtol=0)
            expected = jac @ step
            require(np.linalg.norm((f[i+1] - f[i] - expected)/sigma)
                    < .005 * np.linalg.norm(expected/sigma), "Spectral tangent")
            np.testing.assert_allclose(values[i+1] - values[i], score @ step,
                                       rtol=.005, atol=.005 * np.max(abs(step)))
        gradients.append({k: v for k, v in row.items() if not k.endswith("_comparisons")})
    pressure = []
    for row in summary["temperature_grid_comparisons"]:
        i, j = row["reference"], row["current"]
        z = (pred[j] - pred[i])/sigma
        require(roots[i]["branch"] == roots[j]["branch"] and np.max(abs(z)) < .1
                and np.linalg.norm(z) < .3, "Grid comparison")
        pressure.append(dict(branch=roots[i]["branch"], layers=row["layers"],
                             maximum_sigma=float(np.max(abs(z))), weighted_norm=float(np.linalg.norm(z)),
                             maximum_cell_K=row["piecewise_constant"]["full_column"]["maximum_K"]))
    failed = []
    for attempt in recovery["unsuccessful_attempts"]:
        require(not read(attempt["source"])["equilibrium_verified"]
                and read(attempt["audit"])["evidence_audit_passed"], "Unconfirmed failure")
        failed.append({k: attempt[k] for k in ("layers", "stop_reason", "maximum_scaled_equality_residual")})
    return dict(model_sha256=model["sha256"], parent_sha256=model["descriptor"]["base_model"]["sha256"],
                parameters=grid["parameters"], prior_lower=config["prior_lower"], prior_upper=config["prior_upper"],
                observation=grid["observation_sha256"], roots=roots, failed_a_c482=failed, gradients=gradients,
                pressure=pressure, archive=pins)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = replay()
    with args.output.open("x") as stream:
        print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False), file=stream)
