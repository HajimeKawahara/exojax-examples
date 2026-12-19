"""Replay P7 fits and check every returned equilibrium against its own response."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import recover_rce_p7_2026_12_15 as job
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify


def original(record, report):
    prior, sensitivity, overlap = (ROOT / f"results/rce_wasp18b_p8_{name}.json" for name in
        ("prior_predictive_complete", "spectral_derivatives_complete", "repaired_seed_summary"))
    for path in (prior, sensitivity, overlap, job.SENSITIVITY):
        record(pin(path))
        for src in read(path)["inputs"]:
            record(src)
    prior, sensitivity, overlap = map(read, (prior, sensitivity, overlap))
    for item in (prior, sensitivity):
        record(item["resumed_from"])
        require(item["status"] == "complete" and item["passed"]
                and all(m["status"] == "valid" for m in item["evaluations"]), "Changed October control")
    rng = np.random.default_rng(20261014)
    points = rng.uniform(report["prior_lower"], report["prior_upper"], (4, 3))
    require(np.array_equal(prior["draws"], points) and prior["call_order_independent"]
            and prior["repeat"]["state"] == prior["evaluations"][0]["state"], "Changed prior control")
    for p, row in zip(points, prior["evaluations"], strict=True):
        require(np.array_equal(p, row["parameters"]) and row["state"]["converged"]
                and len(row["prediction"]) == 121 and np.isfinite(row["prediction"]).all(), "Invalid archived point")
    require(overlap["status"] == "complete" and overlap["all_policy_roots_valid"]
            and not overlap["seed_overlap_passed"] and not overlap["passed"]
            and overlap["maximum_boundary_temperature_difference_K"] > .05, "Missing branch disagreement")
    values = sensitivity["evaluations"]
    measured = values[0]
    sigma = np.array(report["sigma"])
    errors = []
    for i, r in enumerate(sensitivity["runs"]):
        d, h = np.array(r["direction"]), r["step"]
        minus, plus = values[2*i+1:2*i+3]
        expected = np.array(measured["spectral_jacobian"])@d
        fd = (np.asarray(plus["prediction"])-minus["prediction"])/(2*h)
        errors.append(float(np.linalg.norm((fd-expected)/sigma)/max(1., np.linalg.norm(expected/sigma))))
    require(len(errors) == 2 and max(errors) <= .005, "Original derivative check failed")
    return dict(archived_prior_draws=len(points), spectral_errors=errors,
        overlap_gap_K=overlap["maximum_boundary_temperature_difference_K"],
        overlap_agreement=overlap["seed_overlap_passed"])


def root(r, p, seed, internal):
    require(r["event"] == "root" and np.array_equal(p, r["parameters"]), "Reordered temperatures")
    t = np.array(r["temperature"])
    state = r["native"]
    mask = np.array(state["convective_mask"])
    require(len(t) == 33 and np.array_equal(t, state["temperature"]+[state["bottom_temperature"]])
            and state["status"] == state["iterations"] == 0 and state["converged"]
            and state["physics_valid"] and state["domain_valid"] and np.all((1500 <= t) & (t <= 4500)),
            "Invalid native certificate")
    x, theta, q0, jac, active = seed
    step, _ = job.branch.active_step(q0+jac[:, 33:]@(p-theta), jac[:, :33], active)
    path = r["path"]
    np.testing.assert_allclose(path[0]["x"], x if np.array_equal(theta, p) else x+step, atol=1.e-13, rtol=0.)
    require(path[-1]["error_K"] <= 2.e-8 and path[-1]["mask"] == mask.tolist()
            and np.max(abs(np.exp(path[-1]["x"])-t)) < 1.e-9, "Wrong fixed starting point or stopping rule")
    q, j = map(np.array, (r["q"], r["jacobian"]))
    flux = np.asarray(state["radiative_flux"])
    error = float(np.max(abs(q[:33]-(flux-internal))))
    balance = float(np.max(abs(flux+state["convective_flux"]-internal)))
    require(error == r["flux_error"] and error <= .001 and balance <= .1
            and np.max(abs(q[33:]-state["stability_residual"])) <= 1.e-8, "Inconsistent energy balance")
    dt, _, margin, defect = job.response(q, j, mask, t)
    require(margin == r["margin"] and defect == r["defect"] and np.array_equal(r["temperature_response"], dt),
            "Unpaired equilibrium response")
    return dict(parameters=p.tolist(), active=np.flatnonzero(mask).tolist(), iterations=len(path),
                flux_error=error, balance=balance, margin=margin, defect=max(defect))


def analyze(source, partial=False):
    archive = {}

    def record(item):
        key = str(verify(item).relative_to(ROOT))
        require(archive.setdefault(key, item["sha256"]) == item["sha256"], "Changed input")

    record(pin(__file__))
    record(pin(source))
    rows = iter(map(json.loads, source.read_text().splitlines()))
    model = next(rows)
    report = model["report"]
    require(model["event"] == "model" and report["inputs"] == list(map(pin, job.FILES))
            and report["runtime"]["backend"] == "cpu" and report["runtime"]["x64"], "Missing P7 model")
    for item in report["inputs"]:
        record(item)
    saved = read(job.setup.SAVED)
    nominal = read(job.setup.NOMINAL)["evaluations"][0]
    seed = tuple(map(np.array, (model["x"], report["parameters"], model["q"], model["matrix"], model["mask"])))
    require(all(report[k] == saved["configuration"][k] for k in ("parameters", "prior_lower", "prior_upper"))
            and len(report["sigma"]) == 121 and report["manifest"] == read(job.setup.ACCEPTANCE)["manifest"]
            and report["observation_sha256"] == saved["observation_sha256"]
            and report["internal_flux"] == 90725.990704 and report["control"] ==
            job.control(SimpleNamespace(internal_flux=report["internal_flux"]), nominal, seed), "Changed controls")
    record(report["manifest"])
    calibration = original(record, report)
    bank, states = {}, []
    reference = None
    while True:
        points, result = job.fit_round(report, bank)
        if not points:
            break
        row = next(rows, None)
        if row is None and partial:
            return len(bank), len(points)
        require(row["event"] == "batch" and row["size"] == len(bank) and np.array_equal(row["points"], points),
                "Changed requests")
        for p in points:
            trial = next(rows, None)
            if trial is None and partial:
                return len(bank), len(points)
            states.append(root(trial, p, seed, report["internal_flux"]))
        if not bank:
            reference = next(rows, None)
            if reference is None and partial:
                return len(bank), len(points)
            require(reference["event"] == "reference", "Missing spectrum control")
        measured = next(rows, None)
        if measured is None and partial:
            return len(bank), len(points)
        d = measured["diagnostics"]
        require(measured["event"] == "resolved" and np.array_equal(points, measured["points"])
                and d["all_chunk_coefficients_verified"] and d["chunk_count"] == 84 and d["resolving_power"] == 700.
                and not np.any(d["splitting_clip_counts"]), "Missing spectrum")
        for p, f, j in zip(points, measured["prediction"], measured["response"], strict=True):
            f, j = np.array(f), np.array(j)
            require(f.shape == (121,) and j.shape == (121, 3) and np.isfinite(f).all() and np.isfinite(j).all()
                    and tuple(p) not in bank, "Invalid spectrum or Jacobian")
            if not bank:
                sigma = np.array(report["sigma"])
                error = np.max(abs((f-nominal["prediction"])/sigma))
                delta = np.linalg.norm((j-nominal["spectral_jacobian"])/sigma[:, None], axis=0)
                scaled = delta/np.maximum(1., np.linalg.norm(j/sigma[:, None], axis=0))
                require(error <= 1.e-6 and error == reference["spectrum_sigma"] and max(scaled) <= 1.e-4
                        and np.array_equal(scaled, reference["jacobian_relative"]), "Changed injection")
            bank[tuple(p)] = (f, j)
    final = next(rows)
    require(final["event"] == "complete" and next(rows, None) is None and final["fits"] == result
            and final["evaluations"] == len(bank) == len(states) and report["inputs"] == final["report"]["inputs"]
            and all(final["report"][k]["restored"] for k in ("execution_adapter", "diffgrid_compatibility",
                    "coefficient_compatibility", "merged_continuation_execution")), "Incomplete recovery")
    require(final["passed"] == all(r["passed"] for r in result), "Altered outcome")
    for fit in result:
        for r in fit["runs"]:
            r.pop("points")
        fit.pop("observed")
    return dict(schema="exojax.rce-recovery/1", archive=archive, calibration=calibration,
                controls=report["control"], reference=reference, states=states, results=result,
                elapsed_s=final["elapsed_s"], passed=final["passed"], hmc_ready=False,
                scope="Two P7 synthetic data sets. The supplied errors and parameter bounds are fixed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summary = analyze(args.source, partial=not args.output)
    if args.output:
        with args.output.open("x") as stream:
            print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False), file=stream)
    print(summary if isinstance(summary, tuple) else (summary["passed"], len(summary["states"])))
