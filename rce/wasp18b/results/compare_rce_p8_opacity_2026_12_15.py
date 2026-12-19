"""Separate the measured change in the B response from a tangent sensitivity screen."""

import argparse
import json
from pathlib import Path

import numpy as np

import branch
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify


def compare():
    archive = {}

    def source(value):
        record = value if isinstance(value, dict) else pin(value)
        path = verify(record)
        archive[str(path.relative_to(ROOT))] = record["sha256"]
        return path

    def pair(stem):
        path = source(ROOT / "results" / ("rce_p8_" + stem + ".json"))
        audit = read(source(path.with_name(path.stem + "_audit.json")))
        data = read(path)
        require(audit["evidence_audit_passed"] and pin(path) in audit["inputs"]
                and data["status"] == "complete", "Unpaired opacity measurement")
        return data

    def arrays(record, *keys):
        with np.load(source(record)) as a:
            return tuple(a[k] for k in keys)

    source(__file__)
    source(branch.__file__)
    study = read(source(ROOT / "mceg/studies/wasp18b/corrected.json"))
    parent = pair("real_gradients_2026-12-04")
    old_spectrum = pair("spectral_gradients_2026-12-04")
    new = pair("corrected_checks_2026-12-06_b_gradient")
    new_spectrum = pair("corrected_checks_2026-12-06_b_spectrum")
    global_test = pair("global_opacity_2026-12-04")
    uv = pair("uv_model_2026-12-05_v2")
    policy = read(source(uv["selected_model"]))
    require(parent["model_fingerprint"] == global_test["model_fingerprint"]
            and parent["model_fingerprint"]["sha256"] == policy["base_model_fingerprint"] == study["parent_sha256"]
            and new["model_fingerprint"]["sha256"] == study["model_sha256"]
            and policy == new["opacity_correction"] and policy["samples_per_band"] == 1025
            and parent["source_profile"] == global_test["source_profile"] == uv["source_profile"]
            and all(r["all_local_gradients_verified"] for r in (old_spectrum, new_spectrum))
            and parent["pressure_nodes_bar"] == new["pressure_nodes_bar"], "Unmatched B roots")
    keys = ("temperature_K", "parameters", "prediction", "sigma", "observed", "spectral_jacobian")
    t0, p0, y0, s, d, j0 = arrays(old_spectrum["measurements"], *keys)
    t1, p1, y1, s1, d1, j1 = arrays(new_spectrum["measurements"], *keys)
    x, jac, q = arrays(parent["temperature_matrix"], "log_temperature", "jacobian", "quantities")
    t, mask = arrays(parent["implicit_measurements"], "temperature_K", "mask")
    t_new, m_new = arrays(new["implicit_measurements"], "temperature_K", "mask")
    n = len(t)
    for a, b in ((t, t0[0]), (t_new, t1[0]), (p0[0], p1[0]), (p0[0], study["parameters"]), (s, s1), (d, d1)):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(np.exp(x), t, rtol=1.e-14)
    require(np.all(s > 0) and len(s) == 121 and n == 483, "Changed observation or pressure grid")
    dy = (y1[0] - y0[0])/s
    j0, j1 = j0/s[:, None], j1/s[:, None]
    g0, g1 = j0.T@((d-y0[0])/s), j1.T@((d-y1[0])/s)
    dt = t_new-t
    actual = dict(max_temperature_change_K=float(np.max(abs(dt))),
        changed_interfaces=(np.flatnonzero(mask != m_new)+1).tolist(),
        maximum_depth_change_sigma=float(np.max(abs(dy))), weighted_depth_norm=float(np.linalg.norm(dy)),
        candidate_log_likelihood_change=float(.5*((d-y0[0])+(d-y1[0]))@(dy/s)),
        relative_weighted_response_change=(np.linalg.norm(j1-j0, axis=0)/np.linalg.norm(j0, axis=0)).tolist(),
        parent_score=g0.tolist(), corrected_score=g1.tolist())
    # Attribute signed net flux increments at fixed T via the active equation
    # at the parent root. The adjoint excludes active flux rows, where the
    # independent equation instead fixes the equilibrium entropy gradient.
    rows = np.r_[0, np.where(mask, np.arange(n, 2*n-1), np.arange(1, n))]
    matrix = jac[rows]
    scale = np.max(abs(matrix), axis=1)
    matrix = matrix/scale[:, None]
    pivot = int(np.argmax(abs(np.diff(t)))) + 1
    weights = -t[pivot]*np.linalg.solve(matrix.T, np.eye(n)[pivot])/scale
    weights[rows >= n] = 0.
    arms = {}
    for row in global_test["arms"]:
        temp, p, edges, bands, total = arrays(row["measurements"], "temperature_K", "parameters",
            "band_edges_cm1", "per_band_flux_cgs", "net_flux_cgs")
        np.testing.assert_array_equal(temp, t)
        np.testing.assert_array_equal(p, p0[0])
        np.testing.assert_allclose(bands[3].sum(axis=1), total, rtol=0., atol=1.e-6)
        require(bands.shape == (4, n, 5522) and row["status"] == "complete", "Incomplete band sum")
        if arms:
            np.testing.assert_array_equal(edges, band_edges)
        band_edges = edges
        arms[row["name"]] = (total, bands[3].copy())
    installed, flux = arms["installed"]
    np.testing.assert_allclose(q[:n], installed-parent["internal_flux_cgs"], atol=1.e-5, rtol=0.)

    def estimate(f):
        # Only the affine complementarity step may move the active set.
        # Its predicted log-temperature shift is not an equilibrium.
        dx, trial_mask = branch.active_step(q+np.r_[f, np.zeros(n-1)], jac, mask)
        change = np.exp(x+dx)-t
        fixed = -t*np.linalg.solve(matrix, np.r_[f, np.zeros(n-1)][rows]/scale)
        np.testing.assert_allclose(weights@f, fixed[pivot], atol=1.e-7, rtol=1.e-9)
        return dict(maximum_flux_cgs=float(np.max(abs(f))), fixed_mask_tangent_K=float(fixed[pivot]),
                    predicted_front_shift_K=float(change[pivot]), predicted_max_K=float(np.max(abs(change))),
                    maximum_node=int(np.argmax(abs(change))), changed_interfaces=int(sum(trial_mask != mask)))

    comparison = {}
    for axis, config in global_test["comparisons"].items():
        lo, mid, high = config["sequence"]
        coarse = estimate(arms[mid][0]-arms[lo][0])
        fine = estimate(arms[high][0]-arms[mid][0])
        increments = weights@(arms[high][1]-arms[mid][1])
        groups = np.add.reduceat(increments, np.arange(0, len(increments), 16))
        np.testing.assert_allclose(groups.sum(), fine["fixed_mask_tangent_K"], atol=1.e-6)
        comparison[axis] = dict(coarse=coarse, fine=fine,
            targeted_groups_K=float(np.sum(increments[policy["band_indices"]])),
            leading_groups=[dict(chunk_index=int(i), signed_K=float(groups[i]),
                            band_start=int(i)*16, band_stop=min(len(increments), int(i+1)*16))
                            for i in np.argsort(-abs(groups))[:8]])
    tu, pu, native, selected, total = arrays(uv["measurements"], "temperature_K", "parameters", "native",
                                            "table_1025", "corrected_net_flux_cgs")
    np.testing.assert_array_equal(t, tu)
    np.testing.assert_array_equal(p0[0], pu)
    np.testing.assert_allclose(flux[:, policy["band_indices"]], native[3], rtol=1.e-10, atol=1.e-5)
    np.testing.assert_allclose(total-installed, (selected[3]-native[3]).sum(axis=1), rtol=0., atol=.001)
    proxy = estimate(total-installed)
    actual.update(front_shift_K=float(dt[pivot]), maximum_node=int(np.argmax(abs(dt))),
                  predictor_error_front_K=float(proxy["predicted_front_shift_K"]-dt[pivot]))
    return dict(schema="exojax.p8-opacity-lineage/1", archive=archive, parent_sha256=study["parent_sha256"],
        corrected_sha256=study["model_sha256"], point=study["parameters"], branch="B", layers=n-1,
        first_node_below_largest_jump=pivot, measured=actual, predicted_parent_to_corrected=proxy,
        parent_resolution_screen=comparison, global_accuracy_verified=False,
        scope="Only the parent-to-corrected comparison uses two equilibria. Coarsening tests use the parent tangent at one state. Chunk rankings are conditional on its mask.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare()
    with args.output.open("x") as stream:
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=stream)
    print(result["measured"])
