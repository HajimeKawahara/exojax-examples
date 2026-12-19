"""Replay a coexisting pair of P7 branches through every NUTS proposal."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

import _rce_p7_energy_2026_12_15 as energy
import analyze_rce_p7_recovery_2026_12_15 as recovery
import run_rce_p7_pair_2026_12_15 as trial
import trajectory_audit
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify


def likelihood(settings):
    """Compute the two branch scores, including the derivative of the prior odds."""
    p0 = np.array(settings["starts"][0])
    y, s, slope = map(np.asarray, (settings["observed"], settings["sigma"], settings["gradient"]))

    def evaluate(p, f, j):
        w = expit(settings["test_log_odds"] + slope@(p-p0))
        r = (y-f)/s
        values = -.5*np.sum(r*r+np.log(2*np.pi*s*s), axis=1)
        terms = np.array([1.-w, w])*np.exp(values-values.max())
        total = terms.sum()
        score = np.einsum("b,bi,bij->j", terms/total, r/s, j)+(terms[1]/total-w)*slope
        return float(values.max()+np.log(total)), score

    return evaluate


def differences(settings, center, bank, probes, states):
    score = likelihood(settings)
    direction = np.array([.4, -.3, .2])
    points = trial.probe_set(center)
    expected = float(score(center, *bank[tuple(center)])[1]@direction)
    sigma = np.array(settings["sigma"])
    tests = []
    for i, h in enumerate((1.e-4, 5.e-5)):
        a, b = points[2*i:2*i+2]
        fm, jm = probes[tuple(a)]
        fp, jp = probes[tuple(b)]
        fd = (score(b, fp, jp)[0]-score(a, fm, jm)[0])/(2*h)
        delta = abs(fd-expected)/(.005+.005*abs(expected))
        analytic = bank[tuple(center)][1]@direction
        distance = np.linalg.norm(((fp-fm)/(2*h)-analytic)/sigma, axis=1)/np.maximum(
            1., np.linalg.norm(analytic/sigma, axis=1))
        errors = []
        for branch in trial.BRANCHES:
            def state(x):
                return states[branch, tuple(x)]
            dt = np.asarray(state(center)["temperature_response"])@direction
            tangent = (np.asarray(state(b)["temperature"])-state(a)["temperature"])/(2*h)
            errors.append(float(np.max(abs(tangent-dt)/(.005+.005*abs(dt)))))
        tests.append(dict(step=h, expected=expected, measured=fd, scaled_score_error=float(delta),
            relative_spectral_errors=distance.tolist(), scaled_temperature_errors=errors,
            passed=bool(delta <= 1. and max(errors) <= 1. and distance.max() <= .005)))
    return tests


def compare_center(bank, settings):
    f, j = next(iter(bank.values()))
    s = np.asarray(settings["sigma"])
    checks = []
    for i, ref in enumerate(read(trial.SPECTRA)["runs"]):
        df = float(np.max(abs((f[i]-ref["prediction"])/s)))
        value = np.asarray(ref["spectral_jacobian"])
        error = np.linalg.norm((j[i]-value)/s[:, None], axis=0)/np.maximum(
            1., np.linalg.norm(value/s[:, None], axis=0))
        require(df <= 1.e-5 and error.max() < .005, "Changed calibration spectrum")
        checks.append(dict(branch=ref["branch"], maximum_sigma=df, relative_response_errors=error.tolist()))
    return checks


def analyze(source, partial):
    meta, settings, refs, files = trial.setup()
    rows = iter(map(json.loads, source.read_text().splitlines()))
    first = next(rows)
    report = first["report"]
    require(first["event"] == "model" and first["settings"] == settings and report["inputs"] == files
            and report["chemical_retry"] == pin(trial.pilot.gas.CONTROL) and report["gas_binding_restored"]
            and all(report[k] == meta[k] for k in ("manifest", "runtime", "sigma", "parameters",
                "prior_lower", "prior_upper", "observation_sha256", "internal_flux")), "Incorrect model")
    archive = {}
    for item in (*map(pin, (__file__, source, recovery.__file__, trajectory_audit.__file__, *energy.FILES)),
                 *files, report["manifest"]):
        key = str(verify(item).relative_to(ROOT))
        require(archive.setdefault(key, item["sha256"]) == item["sha256"], "Changed source")
    original = read(trial.job.setup.SAVED)
    seeds, controls = [], []
    internal = report["internal_flux"]
    for ref in refs:
        row = next(rows, None)
        if row is None and partial:
            return dict(status="initializing", anchors=len(seeds))
        x, p, mask = trial.anchor(ref)
        seed = x, p, np.asarray(row["q"]), np.asarray(row["matrix"]), mask
        require(row["event"] == "anchor" and row["branch"] == ref["branch"]
                and row["checks"] == trial.control(ref, seed, internal), "Changed linearization")
        seeds.append(seed)
        controls.append(row["checks"])

    states, bank, probes, summaries = {}, {}, {}, []
    def pending():
        return dict(status="incomplete", profiles=len(states), pairs=len(bank), controls=len(probes))

    while True:
        replay = trial.trajectory(settings, bank)
        done = replay["status"] == "complete"
        positions = (trial.probe_set(np.array(replay["visited"][1])) if done else np.array([replay["requested"]]))
        row = next(rows, None)
        if row is None and partial:
            return pending()
        require(row["event"] == "batch" and row["stage"] == ("derivative" if done else "tree")
                and row["replay"] == replay and np.array_equal(row["positions"], positions),
                "Changed NUTS history or controls")
        for p in positions:
            for i, (branch, seed) in enumerate(zip(trial.BRANCHES, seeds, strict=True)):
                r = next(rows, None)
                if r is None and partial:
                    return pending()
                key = branch, tuple(p)
                require(r and r["branch"] == branch and key not in states, "Repeated or reordered root")
                state = recovery.root(r, p, seed, internal)
                state.update(branch=branch, shift_K=trial.membership(r, i, seeds),
                             energy=energy.rates(r, original))
                summaries.append(state)
                states[key] = r
        spectra = next(rows, None)
        if spectra is None and partial:
            return pending()
        trial.accept(positions, spectra, probes if done else bank)
        if len(bank) == 1:
            compare_center(bank, settings)
        if done:
            break
    closed = next(rows, None)
    if closed is None and partial:
        return pending()
    require(closed["event"] == "complete" and closed["trace"] == replay and closed["pairs"] == len(bank)
            and closed["report"]["inputs"] == files and not closed["hmc_ready"] and next(rows, None) is None
            and list(bank) == list(map(tuple, replay["visited"])) and len(states) == 2*(len(bank)+4)
            and all(closed["report"][k]["restored"] for k in ("execution_adapter", "diffgrid_compatibility",
                 "coefficient_compatibility", "merged_continuation_execution")), "Unaccounted physical evaluation")
    integrated = trajectory_audit.check(settings, 0, replay, bank, likelihood=likelihood(settings))
    checks = differences(settings, np.array(replay["visited"][1]), bank, probes, states)
    return dict(schema="exojax.p7-two-solution-nuts/1", archive=archive, controls=controls, settings=settings,
        paired_positions=len(bank), checks=checks, trajectory=integrated, states=summaries,
        independent_spectra=len(states), calibration=compare_center(bank, settings),
        energy=energy.summarize([s["energy"] for s in summaries]), passed=all(c["passed"] for c in checks),
        scope="Two synthetic NUTS transitions with explicit varying test odds. No branch probabilities inferred.",
        posterior_verified=False, physical_prior_calibrated=False, hmc_ready=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.source, not args.output)
    if args.output:
        with args.output.open("x") as stream:
            print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=stream)
    print({k: v for k, v in result.items() if not isinstance(v, (dict, list))})
