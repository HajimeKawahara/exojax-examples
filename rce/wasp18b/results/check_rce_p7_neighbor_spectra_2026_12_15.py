"""Compare the physical P7 spectra at the same parameters after displacing the front."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

import check_rce_p7_fixed_noise_2026_12_15 as noise
import check_rce_p7_neighboring_roots_2026_12_15 as roots
import run_rce_p7_neighboring_roots_2026_12_15 as startup
from check_rce_p7_common_prior_2026_12_15 import ROOT, STUDY, bank, comparison, job, pin, read, require, verify


PROOF = STUDY/"neighbors.json"
PREVIOUS = ROOT/"results/rce_p7_bank_2026_12_15_1.jsonl"
PILOT = ROOT/"results/rce_p7_fixed_2026_12_15.jsonl"
PATHS = [ROOT/f"results/rce_p7_neighboring_roots_2026_12_15_checked_{side}.jsonl" for side in roots.SIDES]
SHARED = bank.pilot.controls.check.shared


def inputs():
    proof = roots.compare(PATHS)
    require(proof == read(PROOF) and proof["evaluations"] == 9 and proof["failures"] == 0, "Uncertified inputs")
    groups = [roots.bounded.READ(path)[1:-1] for path in PATHS]
    files = [*bank.inputs()[2], *map(pin, (__file__, roots.__file__, startup.__file__, PROOF, PREVIOUS,
             noise.__file__, SHARED.__file__, STUDY/"fixed_noise.json", STUDY/"fixed.json", PILOT, STUDY/"bank.json",
             STUDY/"requests_fixed.json", startup.FIRST+".log", startup.FIRST+".jsonl", *PATHS))]
    for item in files:
        verify(item)
    require(pin(PREVIOUS)["sha256"] == read(STUDY/"bank.json")["archive"][str(PREVIOUS.relative_to(ROOT))],
            "Different prior")
    return groups, files


def measure(path):
    groups, files = inputs()
    report, blocks = dict(inputs=files), []
    start = monotonic()

    def progress(key):
        print(round(monotonic()-start, 2), key, flush=True)

    def chunk(i, count, elapsed):
        if i == 1 or i%10 == 0 or i == count:
            progress(f"resolved {i}/{count} {elapsed:.3g} s")

    with bank.check.centered.opened(report, progress) as (column, context, _):
        require(column.pressure.size == 32 and len(column.ckd) == 8, "Different thermal column")
        with job.model.accepted_coefficient_reader(column, report):
            spectrum = SHARED.prepare(column)
            for group in groups:
                progress(group[0]["group"])
                t, p, dt = [np.array([r[k] for r in group]) for k in
                            ("temperature", "parameters", "temperature_response")]
                f, j, details = spectrum(t, p, dt, chunk)
                bank.pilot.accept(p, f, j, details, {})
                blocks.append(dict(side=group[0]["group"], points=p, prediction=f, response=j, diagnostics=details))
    for item in files:
        verify(item)
    with path.open("x") as stream:
        print(json.dumps(job.serializable(dict(report=report, blocks=blocks)), allow_nan=False), file=stream)


def review(path):
    groups, files = inputs()
    raw = read(path)
    report = raw["report"]
    archive = read(PROOF)["archive"]
    for item in [*files, pin(path), report["manifest"]]:
        key = str(verify(item).relative_to(ROOT))
        require(archive.setdefault(key, item["sha256"]) == item["sha256"], "Conflicting input")
    prior = roots.bounded.READ(PREVIOUS)
    meta = prior[0]["report"]
    require(report["runtime"]["backend"] == "cpu" and report["runtime"]["x64"]
            and report["inputs"] == files and report["gas_binding_restored"] and all(report[k]["restored"]
            for k in ("execution_adapter", "merged_continuation_execution", "diffgrid_compatibility",
                      "coefficient_compatibility")) and all(report[k] == meta[k] for k in
                ("parameters", "sigma", "prior_lower", "prior_upper", "chemical_retry", "manifest",
                 "observation_sha256")), "Different column or adapters")
    values = []
    for side, group, block in zip(roots.SIDES, groups, raw["blocks"], strict=True):
        require(side == block["side"] and [r["parameters"] for r in group] == block["points"], "Changed request")
        stored = {}
        bank.pilot.accept(block["points"], block["prediction"], block["response"], block["diagnostics"], stored)
        values.append(stored)
    fixed = read(STUDY/"fixed.json")
    pilot = roots.bounded.READ(PILOT)
    s = np.array(report["sigma"])
    require(fixed["archive"][str(PILOT.relative_to(ROOT))] == pin(PILOT)["sha256"] and fixed["candidate_data"]
            and pilot[5]["event"] == "resolved" and fixed["observation_sha256"] == report["observation_sha256"]
            and np.array_equal(s, pilot[0]["settings"]["sigma"]), "Different observation")
    # The compact replay stores residuals against zero. Use the original measured depths here.
    y = np.array(pilot[0]["settings"]["observed"])
    check = read(STUDY/"requests_fixed.json")
    delta = np.asarray(pilot[5]["prediction"][0])-y
    require(y.shape == s.shape == (121,) and check["replay"]["exact_events"]
            and pilot[5]["points"][0] == check["responses"][0]["point"]
            and np.array_equal(delta, check["responses"][0]["residual"]),
            "Unpaired candidate observation")
    control = delta/s
    common = noise.covariance(read(STUDY/"fixed_noise.json")["tests"]["totality"]["training"])
    k = tuple(groups[-1][0]["parameters"])
    f, j = comparison.samples(prior)[k]
    g, response = values[-1][k]
    repeat = max(abs((g-f)/s))
    slopes = np.linalg.norm((response-j)/s[:, None], axis=0)/np.maximum(1., np.linalg.norm(j/s[:, None], axis=0))
    require(repeat < 1.e-6 and max(slopes) < 1.e-4, "Different central branch")
    results = []
    for i, state in enumerate(groups[-1]):
        p = tuple(state["parameters"])
        f, j = [np.stack(x) for x in zip(*(record[p] for record in values), strict=True)]
        z = (y-f)/s
        cases = {}
        for label, cov in (("supplied", np.eye(len(s))), ("fixed", common)):
            residual = np.linalg.solve(cov, z.T).T
            chi = np.sum(z*residual, axis=1)
            gradient = np.einsum("kij,ki->kj", j/s[:, None], residual)
            pairs = []
            for a, b in ((0, 1), (0, 2), (1, 2)):
                delta = z[a]-z[b]
                ratio = delta@(residual[a]+residual[b])/2.
                np.testing.assert_allclose(ratio, (chi[a]-chi[b])/2., rtol=1.e-11, atol=1.e-9)
                pairs.append(dict(first=roots.SIDES[a], second=roots.SIDES[b],
                    distance=np.sqrt(delta@np.linalg.solve(cov, delta)), log_ratio=ratio))
            cases[label] = dict(chi_square=chi, score=gradient, pairs=pairs,
                                reference_chi_square=control@np.linalg.solve(cov, control))
        results.append(dict(parameters=p, temperature_K=[group[i]["temperature"][9] for group in groups], cases=cases))
    return job.serializable(dict(schema="exojax.p7-neighbor-spectra/1", archive=archive, points=results,
        order=roots.SIDES, nominal_bin_change=repeat, relative_derivative_change=slopes,
        branch_prior_assigned=False, support_verified=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "review"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "run":
        measure(args.path)
    else:
        result = review(args.path)
        if args.output:
            with args.output.open("x") as stream:
                print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), file=stream)
        print([p["cases"]["supplied"]["chi_square"] for p in result["points"]])
