"""Measure likelihood differences and the span of the physical P8 checks."""

import argparse
import json
from pathlib import Path

import numpy as np

import _rce_p8_checked_column_2026_12_15 as checked
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify


def scales():
    study = read(checked.ARCHIVE)
    archive = {}

    def register(item, frozen=False):
        name = str(verify(item).relative_to(ROOT))
        require(archive.setdefault(name, item["sha256"]) == item["sha256"]
                and (not frozen or study["archive"][name] == item["sha256"]), "Unverified inputs")
        return ROOT / name

    for path in (__file__, checked.__file__, checked.ARCHIVE):
        register(pin(path))
    require(pin(checked.ARCHIVE)["sha256"] == checked.REVIEW, "Review changed")
    prefix = ROOT / "results/rce_p8_corrected_checks_2026-12-06"

    def measured(name):
        path = Path(f"{prefix}_{name}.json")
        obj = read(register(pin(path), True))
        audit = read(register(pin(path.with_name(path.stem + "_audit.json")), True))
        require(obj["model_fingerprint"]["sha256"] == study["model_sha256"]
                and audit["evidence_audit_passed"] and pin(path) in audit["inputs"], "Unpaired P8 result")
        return obj

    grid = measured("grid")
    values, y, sigma = map(np.array, (grid["predictions"], grid["observation"]["observed"], grid["uncertainty"]))
    require(values.shape == (6, 121) and y.shape == sigma.shape == (121,) and np.all(sigma > 0.)
            and grid["parameters"] == study["parameters"] and grid["observation_sha256"] == study["observation"],
            "Different observation or point")
    ref = {}
    for i, (row, root) in enumerate(zip(grid["descriptors"], study["roots"], strict=True)):
        label = row["branch"] + str(row["layers"])
        require((row["branch"], row["layers"]) == (root["branch"], root["layers"]) and label not in ref,
                "Different pressure ordering")
        z = (y-values[i])/sigma
        ll = -.5*(z@z)-np.log(sigma*np.sqrt(2*np.pi)).sum()
        np.testing.assert_allclose(ll, root["log_likelihood"], rtol=0., atol=1.e-9)
        ref[label] = i, ll, z@z

    def difference(first, second):
        i, left, x = ref[first]
        k, right, u = ref[second]
        delta = (values[k]-values[i])/sigma
        projection = ((y-values[i])/sigma) @ delta
        cost = .5*(delta@delta)
        np.testing.assert_allclose(projection-cost, right-left, rtol=0., atol=1.e-9)
        return dict(first=first, second=second, matched_grid=first[1:] == second[1:],
                    data_chi_square=[x, u], normalized_distance=float(np.linalg.norm(delta)),
                    largest_bin=float(max(abs(delta))), expected_log_ratio_under_first=-cost,
                    residual_projection=projection, candidate_log_ratio=right-left)

    pairs = [difference(a, b) for a, b in (("a354", "b354"), ("a418", "b418"), ("a450", "b482"))]
    refined = [difference(row["branch"]+str(row["layers"][0]), row["branch"]+str(row["layers"][1]))
               for row in study["pressure"]]
    for row, item in zip(study["pressure"], refined, strict=True):
        np.testing.assert_allclose(row["weighted_norm"], item["normalized_distance"], atol=1.e-12, rtol=0.)

    lo, hi, center = map(np.array, (study["prior_lower"], study["prior_upper"], study["parameters"]))
    u = (center-lo)/(hi-lo)
    dz = (hi-lo)*u*(1-u)
    prior = 2*u*(1-u)
    measurements = {}
    for name in ("a450", "b482"):
        branch = name[0]
        report = measured(branch+"_spectrum")
        request = read(register(pin(ROOT / f"results/rce_p8_transition_2026_12_15_1_{branch}_request.json")))
        for item in request["inputs"]:
            register(item)
        require(request["status"] == "pending" and request["branch"] == branch and request["step"] == 1
                and request["model_sha256"] == study["model_sha256"]
                and request["initial_parameters"] == center.tolist() and report["measurements"] in request["inputs"],
                "Different trajectory")
        with np.load(register(report["measurements"], True)) as z:
            p, t, pred, dt, j = (z[k] for k in ("parameters", "temperature_K", "prediction",
                                                "temperature_response", "spectral_jacobian"))
            require(np.array_equal(p[0], center) and np.array_equal(z["sigma"], sigma)
                    and np.array_equal(y, z["observed"]) and p.shape == (17, 3)
                    and np.max(abs((values[ref[name][0]]-pred[0])/sigma)) < 1.e-10,
                    "Wrong center or uncertainty")
        h = np.array(request["requested"])-center
        J = j*dz/sigma[:, None]
        # Curvature at the noiseless injection, including the logit Jacobian.
        metric = J.T@J+np.diag(prior)
        unit = np.linalg.cholesky(np.linalg.inv(metric))
        np.testing.assert_allclose(unit.T@metric@unit, np.eye(3), rtol=1.e-10, atol=1.e-10)
        first = np.linalg.norm(j@h/sigma)
        length = np.linalg.norm(np.linalg.solve(unit, h/dz))
        np.testing.assert_allclose(length**2, first**2 + prior@(h/dz)**2, rtol=1.e-10)
        actual = (pred[1:]-pred[0])/sigma
        error = actual - (p[1:]-center)@j.T/sigma
        measurements[name] = dict(normalized_probe_distances=np.linalg.norm(actual, axis=1).tolist(),
            largest_probe_linear_error=float(np.max(np.linalg.norm(error, axis=1))),
            largest_probe_temperature_K=float(np.max(abs(t[1:]-t[0]))),
            first_request=h.tolist(), predicted_first_distance=first, predicted_maximum_K=float(max(abs(dt@h))),
            first_local_length=length, spectral_singular_values=np.linalg.svd(J, compute_uv=False).tolist(),
            relative_to_prior=np.linalg.svd(J/np.sqrt(prior), compute_uv=False).tolist(),
            local_parameter_scales=np.linalg.norm(dz[:, None]*unit, axis=1).tolist())
    return dict(schema="exojax.rce-likelihood-scales/1", archive=archive, model_sha256=study["model_sha256"],
        candidate_pairs=pairs, grid=refined, injection=measurements, parameters=center.tolist(),
        scope="Pointwise Gaussian likelihood ratios. The curvature refers only to the noiseless injection.",
        branch_weights_inferred=False, observed_fit=False, posterior_widths_estimated=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    record = scales()
    if args.output:
        with args.output.open("x") as stream:
            print(json.dumps(record, sort_keys=True, indent=2, allow_nan=False), file=stream)
    print([(item["first"], item["second"], item["normalized_distance"], item["candidate_log_ratio"])
           for item in record["candidate_pairs"]])
