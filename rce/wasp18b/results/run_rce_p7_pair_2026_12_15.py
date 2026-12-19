"""Two-solution NUTS with the measured 32-layer atmospheres and synthetic odds."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import numpyro

import marginal
import paired_nuts
import run_rce_p7_pilot_2026_12_15 as pilot
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify


job = pilot.job
HISTORY = ROOT / "mceg/studies/wasp18b/marginal.json"
SPECTRA = ROOT / "results/rce_wasp18b_p8_branch_spectra.json"
PROFILES = ROOT / "results/rce_wasp18b_p8_branch_derivatives.json"
BRANCHES = ("prior_18", "prior_10")
SETTINGS = dict(warmup=0, draws=2, max_depth=2, step_size=.012, target_accept=.85,
                inverse_mass=np.diag([.04, 1., 16.]).tolist())
SLOPE = np.array([.2, -.7, 1.1])


def setup():
    meta, _, files = pilot.experiment()
    record = read(HISTORY)
    for p in (SPECTRA, PROFILES):
        require(record["archive"][str(p.relative_to(ROOT))] == pin(p)["sha256"], "Changed branch")
    spectra, roots = read(SPECTRA), read(PROFILES)
    prior = np.array(spectra["parameters"])
    require(record["passed"] and roots["parameters"] == spectra["parameters"]
            and spectra["observation"]["sha256"] == meta["observation_sha256"]
            and spectra["observation"]["uncertainty"] == meta["sigma"], "Different target or noise")
    for i, (key, active) in enumerate(zip(BRANCHES, (4, 6), strict=True)):
        r, s = roots["runs"][i], spectra["runs"][i]
        require(r["passed"] and s["passed"] and r["strict_root"] and r["branch"] == key == s["branch"]
                and np.flatnonzero(r["state"]["convective_mask"]).tolist() == [active], "Changed anchor")
    mid = np.mean([r["prediction"] for r in spectra["runs"]], axis=0)
    y = mid+np.random.default_rng(20261014).normal(size=len(mid))*np.asarray(meta["sigma"])
    settings = dict(SETTINGS, lower=meta["prior_lower"], upper=meta["prior_upper"], starts=[prior.tolist()],
                    sigma=meta["sigma"], observed=y.tolist(), seeds=[20261215], branches=list(BRANCHES),
                    noise_seed=20261014, test_log_odds=float(np.log(3.)), gradient=SLOPE.tolist())
    inputs = list(map(pin, (__file__, paired_nuts.__file__, marginal.__file__, HISTORY, SPECTRA, PROFILES)))
    return meta, settings, roots["runs"], [*inputs, *files]


def trajectory(settings, bank):
    anchor = np.array(settings["starts"][0])

    def log_odds(p):
        return settings["test_log_odds"] + (p-anchor)@np.array(settings["gradient"])

    def lookup(p):
        if tuple(p) not in bank:
            raise paired_nuts.NeedEvaluation(p)
        return bank[tuple(p)]

    return paired_nuts.trajectory(lookup, log_odds, settings["observed"], settings["sigma"],
        np.array(settings["lower"]), np.array(settings["upper"]), anchor, seed=settings["seeds"][0],
        **{k: settings[k] for k in SETTINGS})


def probe_set(center):
    direction = np.array([.4, -.3, .2])
    return np.array([center+sign*h*direction for h in (1.e-4, 5.e-5) for sign in (-1., 1.)])


def anchor(row):
    s = row["state"]
    return (np.log(np.r_[s["temperature"], s["bottom_temperature"]]), np.array(row["parameters"]),
            np.array(s["convective_mask"]))


def control(reference, seed, internal):
    x, _, q, j, m = seed
    dt, a, _, _ = job.response(q, j, m, np.exp(x))
    err = float(np.max(abs(q[:len(x)]+internal-reference["state"]["radiative_flux"])))
    matrix = float(np.max(abs(a-reference["residual_jacobian"])/(1.e-4+1.e-4*abs(a))))
    response = float(np.max(abs(dt-reference["temperature_response"])/(.005+.005*abs(dt))))
    require(err < .001 and matrix <= 1. and response <= 1., "Changed reference derivative")
    return dict(maximum_flux_difference=err, scaled_matrix=matrix, scaled_response=response)


def membership(row, i, seeds):
    t = np.asarray(row["temperature"])
    near, far = [np.exp(seed[0]) for seed in (seeds[i], seeds[1-i])]
    change = float(np.max(abs(t-near)))
    require(np.array_equal(row["native"]["convective_mask"], seeds[i][-1])
            and 2*change < np.max(abs(near-far)), "Ambiguous local branch")
    return change


def accept(positions, resolved, bank):
    repeated = np.repeat(positions, 2, axis=0)
    require(resolved["event"] == "resolved" and np.array_equal(repeated, resolved["points"]),
            "Mismatched evaluation pair")
    f, j = [np.asarray(resolved[k]) for k in ("prediction", "response")]
    # Supply separate keys for the coefficient and shape checks on duplicate positions.
    pilot.accept(np.c_[repeated, np.arange(len(repeated))%2], f, j, resolved["diagnostics"], {})
    for i, p in enumerate(positions):
        require(tuple(p) not in bank, "Duplicate pair")
        bank[tuple(p)] = f[2*i:2*i+2], j[2*i:2*i+2]


def run(record, checkpoint):
    meta, settings, refs, files = setup()
    report = dict(inputs=files, numpyro=numpyro.__version__, numpy=np.__version__,
                  scope="Two short integrations at synthetic, parameter-dependent odds. No physical prior inferred.")
    with pilot.gas.opened(report, checkpoint) as (column, context, _):
        require(column.pressure.size == 32 and len(column.ckd) == 8 and all(
                meta[k] == report[k] for k in ("manifest", "observation_sha256", "prior_lower", "prior_upper",
                                                "parameters", "sigma")), "Physical setup changed")
        forward = job.blocks.prepare(column, context)
        native = job.host.host_solver(column.solver_arguments, dict(column.solver_options, max_iterations=1,
            max_active_set_iterations=1, valid_temperature=column.temperature_valid),
            context.bind(column.evaluate, column))
        report["internal_flux"] = float(column.internal_flux)
        record("model", report=report, settings=settings)
        seeds = []
        for row in refs:
            x, p, m = anchor(row)
            q, matrix = forward(x, p, derivative=True)
            seed = x, p, q, matrix, m
            checks = control(row, seed, report["internal_flux"])
            seeds.append(seed)
            record("anchor", branch=row["branch"], q=q, matrix=matrix, checks=checks)
            checkpoint(row["branch"])
        with job.model.accepted_coefficient_reader(column, report):
            spectra = pilot.controls.check.shared.prepare(column)
            bank = {}

            def measure(points, stage, target, trace):
                record("batch", stage=stage, positions=points, replay=trace)
                results = []
                for point in points:
                    for i, seed in enumerate(seeds):
                        checkpoint(f"solve {BRANCHES[i]} {point.tolist()}")
                        row = job.solve(seed, point, forward, native, report["internal_flux"], checkpoint)
                        record("root", branch=BRANCHES[i], **row)
                        membership(row, i, seeds)
                        results.append(row)

                def progress(i, count, seconds):
                    if i == 1 or i%10 == 0 or i == count:
                        checkpoint(f"resolved {i}/{count} {seconds:.3g} s")

                repeated = np.repeat(points, 2, axis=0)
                f, j, details = spectra([r["temperature"] for r in results], repeated,
                    [r["temperature_response"] for r in results], progress)
                item = dict(points=repeated, prediction=f, response=j, diagnostics=details)
                record("resolved", **item)
                accept(points, dict(event="resolved", **item), target)
                checkpoint(f"verified {stage} {len(target)}")

            while True:
                trial = trajectory(settings, bank)
                if trial["status"] == "complete":
                    break
                require(len(bank) < 7, "Tree exceeded its finite budget")
                measure(np.array([trial["requested"]]), "tree", bank, trial)
            require(len(bank) >= 2, "No physical proposal")
            measure(probe_set(np.array(trial["visited"][1])), "derivative", {}, trial)
    for item in files:
        verify(item)
    require(all(report[k]["restored"] for k in ("execution_adapter", "merged_continuation_execution",
            "diffgrid_compatibility", "coefficient_compatibility")), "Unrestored physical adapter")
    record("complete", trace=trial, report=report, pairs=len(bank), hmc_ready=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    start = monotonic()
    with args.output.open("x") as stream:
        def checkpoint(stage):
            elapsed = monotonic()-start
            print(round(elapsed, 2), stage, flush=True)
            require(elapsed < 25200., "Budget exhausted")

        def record(event, **fields):
            row = dict(event=event, elapsed_s=monotonic()-start, **fields)
            print(json.dumps(job.serializable(row), allow_nan=False), file=stream, flush=True)

        try:
            run(record, checkpoint)
        except Exception as exc:
            record("failed", error=str(exc))
            raise
