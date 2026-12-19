"""Compare fixed-parameter, fully implicit gradients across pressure grids."""

import argparse
import json
from pathlib import Path

import numpy as np

import analyze_rce_p8_energy_2026_12_15 as receipts
import measure_rce_p8_common_grid_2026_12_15 as grid
import measure_rce_p8_reuse_2026_12_15 as shared
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify


def measure(source, branch, layers, profile, expected_p):
    with np.load(verify(source)) as data:
        p = data["parameters"][0]
        j, s, t, dt, f, y = (data[k] for k in ("spectral_jacobian", "sigma", "temperature_K",
                                    "temperature_response", "prediction", "observed"))
    require(np.array_equal(p, expected_p) and j.shape == (121, 3) and dt.shape == (layers+1, 3)
            and profile["fixed_parameters"] == p.tolist() and (s > 0.).all(), "Wrong profile or response")
    pressure = np.asarray(profile["variant_case"]["pressure_boundaries_bar"])
    require(pressure.shape == (layers+1,) and np.all(np.diff(pressure) > 0.), "Wrong pressure faces")
    return dict(branch=branch, layers=layers, f=f[0], t=t[0], J=j/s[:, None], s=s, r=(y-f[0])/s, y=y,
                g=j.T@((y-f[0])/s**2), dt=dt, log_faces=np.log(pressure))


def compare(a, b, p, low, high):
    """Use common pressure faces for the thermal field and common bins for the spectra."""
    require(np.array_equal(a["s"], b["s"]) and np.array_equal(a["y"], b["y"])
            and a["log_faces"][0] == b["log_faces"][0] and a["log_faces"][-1] == b["log_faces"][-1],
            "Different observation or atmosphere limits")
    faces = np.unique(np.r_[a["log_faces"], b["log_faces"]])
    faces = faces[np.r_[True, np.diff(faces) > 64*np.finfo(float).eps]]
    mid = (faces[:-1]+faces[1:])/2
    ids = [np.searchsorted(r["log_faces"], mid)-1 for r in (a, b)]
    delta = a["dt"][ids[0]]-b["dt"][ids[1]]
    rms = np.sqrt(np.average(delta**2, weights=np.diff(faces), axis=0))
    gap = b["J"]-a["J"]
    spectral = np.linalg.norm(gap, axis=0)
    relative = spectral/np.maximum(1., np.linalg.norm(b["J"], axis=0))
    drift = b["g"]-a["g"]
    from_signal = a["J"].T@(b["r"]-a["r"])
    from_response = gap.T@b["r"]
    np.testing.assert_allclose(drift, from_signal+from_response, atol=1.e-9, rtol=1.e-10)
    u = (p-low)/(high-low)
    w = u*(1-u)*(high-low)
    operator = b["J"]*w
    gram = operator.T@operator+np.diag(2*u*(1-u))
    transformed = (gap*w)@np.linalg.cholesky(np.linalg.inv(gram))
    return dict(first=a["branch"]+str(a["layers"]), second=b["branch"]+str(b["layers"]),
        maximum_temperature_response_difference=np.max(abs(delta), axis=0).tolist(),
        rms_temperature_response_difference=rms.tolist(),
        maximum_pressure_bar=np.exp(mid[np.argmax(abs(delta), axis=0)]).tolist(),
        normalized_spectrum_difference=float(np.linalg.norm((b["f"]-a["f"])/b["s"])),
        spectral_response_difference=spectral.tolist(), relative_response_difference=relative.tolist(),
        local_operator_difference=float(np.linalg.svd(transformed, compute_uv=False)[0]),
        candidate_score_difference=drift.tolist(), due_to_spectrum=from_signal.tolist(),
        due_to_derivative=from_response.tolist())


def review(layers):
    study = read(grid.checked.ARCHIVE)
    p, low, high = [np.array(study[k]) for k in ("parameters", "prior_lower", "prior_upper")]
    archive, states, measures = {}, {}, {}

    def register(item, frozen=False):
        source = verify(item)
        name = str(source.relative_to(ROOT))
        require(archive.setdefault(name, item["sha256"]) == item["sha256"] and
                (not frozen or item["sha256"] == study["archive"][name]), "Different evidence")
        return source

    for path in (__file__, receipts.__file__, grid.__file__, grid.checked.ARCHIVE):
        register(pin(path))
    require(pin(grid.checked.ARCHIVE)["sha256"] == grid.checked.REVIEW, "Different pressure study")
    for branch, count in (("a", 450), ("b", 482)):
        a = grid.checked.anchor(branch)
        prefix = ROOT / f"results/rce_p8_corrected_checks_2026-12-06_{branch}_spectrum"
        path = register(pin(prefix.with_suffix(".npz")), True)
        saved = read(register(pin(prefix.with_suffix(".json")), True))
        original = read(register(pin(Path(str(prefix)+"_audit.json")), True))
        register(a.descriptor["source"], True)
        require(saved["measurements"] == pin(path) and original["evidence_audit_passed"]
                and saved["likelihood_gradients_verified"], "Changed fine reference")
        point = measure(pin(path), branch, count, a.saved, p)
        gradient = next(r for r in study["gradients"] if r["branch"] == branch)
        np.testing.assert_allclose(point["g"], gradient["log_likelihood_gradient"], rtol=1.e-10)
        states[branch, count] = point

    for n in layers:
        prefix = f"results/rce_p8_common_{n}_2026_12_15_shared"
        status = read(register(pin(ROOT / (prefix + "_status.json"))))
        plan = read(register(status["plan"]))
        require(status["status"] == "complete" and plan["drivers"]["review"] == pin(shared.__file__)
                and status["completed_stages"] == [key for b in "ba" for key in
                    (b+"_root", b+"_root_audit", b, b+"_audit")], "Unfinished gradient sequence")
        for item in plan["inputs"]:
            register(item)
        requests = [register(plan["requests"][b]) for b in "ba"]
        checks = read(register(plan["control"]))
        require(checks["controls_passed"] and all(checks[k] == v for k, v in
                shared.controls(requests, None).items()), "Changed pressure controls")
        for branch in "ba":
            a = grid.anchor(branch, n)
            for stage, audit in ((branch+"_root", shared.audit_root), (branch, shared.audit_spectrum)):
                path, proof = receipts.paired(prefix, stage, archive)
                record = read(path)
                actual = audit(path)
                require(actual["evidence_audit_passed"] and actual["branch"] == branch and actual["layers"] == n
                        and all(proof[k] == v for k, v in actual.items()), "Failed pressure replay")
                for item in actual["inputs"]:
                    register(item)
                if stage.endswith("_root"):
                    for item in (record["independent_measurements"], record["physical_batch_controls"]["measurements"]):
                        register(item)
                    center = pin(path)
                    require(record["request"] == plan["requests"][branch], "Changed request")
                    root = dict(actual["comparison"], direct=actual["direct_checks"],
                                shared_flux=actual["shared_flux_checks"])
                else:
                    require(record["root"] == center, "Wrong derivative for this grid")
                    states[branch, n] = measure(record["measurements"], branch, n, a.saved, p)
                    measures[branch+str(n)] = dict(checked=actual["physical_response_verified"], root=root,
                        measurements=actual["comparisons"], replay_sigma=record["replay_sigma"])
    pairs = []
    for branch in "ab":
        group = [states[key] for key in sorted(states) if key[0] == branch]
        pairs.extend(compare(a, b, p, low, high) for a, b in zip(group, group[1:]))
    for n in layers:
        pairs.append(compare(states["a", n], states["b", n], p, low, high))
    return dict(schema="exojax.rce-grid-gradient/1", archive=archive, comparisons=pairs,
        scores={name+str(n): s["g"].tolist() for (name, n), s in states.items()},
        shared_grids=list(layers), measured=measures, model_sha256=study["model_sha256"],
        all_local_checks=bool(measures) and all(r["checked"] for r in measures.values()),
        scope="Fixed physical parameters. The local operator uses the injection curvature of the second point.",
        whole_prior_verified=False, hmc_ready=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, nargs="+", default=[354, 418], choices=(354, 418))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    require(args.layers == sorted(set(args.layers)), "Invalid order")
    result = review(args.layers)
    if args.output:
        with args.output.open("x") as stream:
            print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=stream)
    print(result["all_local_checks"])
    for row in result["comparisons"]:
        print(row["first"], row["second"], row["relative_response_difference"])
