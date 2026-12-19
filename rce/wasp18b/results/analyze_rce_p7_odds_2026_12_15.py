"""Check P7 likelihood scores at coexisting solutions under explicit test odds."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import expit

import analyze_rce_p7_selection_2026_12_15 as selected
import resume_rce_p7_switch_2026_12_15 as switch
import likelihood
import marginal
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify

STUDY = ROOT/"mceg/studies/wasp18b"
PAIR = ROOT/"results/rce_p7_pair_2026_12_15.jsonl"
PATHS = [ROOT/f"results/rce_p7_switch_2026_12_15_prepared_{n}.jsonl" for n in (0, 1)]


def inputs():
    trial = switch.checked()
    with patch.object(switch.trial, "inputs", lambda: trial):
        audit = switch.audit.analyze(PATHS)
    cross = audit["cross"]
    require(audit["consistent_on_fixed_anchors"] and cross["historical_indices"] == [4, 4, 0]
            and not cross["check"]["passed"], "Unmatched histories")
    pair = selected.analyze("paired", PAIR)
    require(pair == read(STUDY/"paired.json") and pair["passed"], "Changed two-solution pilot")
    archive = audit["archive"]
    sources = [__file__, STUDY/"paired.json", likelihood.__file__, marginal.__file__]
    for item in [*map(pin, sources), *(dict(path=str(ROOT/k), sha256=h) for k, h in pair["archive"].items())]:
        name = str(verify(item).relative_to(ROOT))
        require(archive.setdefault(name, item["sha256"]) == item["sha256"], "Input conflict")
    obs = read(switch.trial.EXPERIMENTS[3])["observation"]
    rows = selected.pilot.continuation.read_rows(PAIR)
    settings = rows[0]["settings"]
    require(obs["sha256"] == rows[0]["report"]["observation_sha256"]
            and settings["sigma"] == obs["uncertainty"] and settings["observed"] != obs["fp_fs"]
            and settings["branches"] == ["prior_18", "prior_10"], "Inconsistent measurements")
    plan = dict(settings, observed=obs["fp_fs"])
    groups = []
    for index, path in zip((0, 4), PATHS, strict=True):
        rows = selected.pilot.continuation.read_rows(path)
        z = next(r for r in rows if r["event"] == "resolved")
        roots = [r for r in rows if r["event"] == "root" and r["index"] == index]
        require(z["points"] == cross["positions"] == [r["parameters"] for r in roots],
                "Unpaired stencil")
        groups.append(z)
    points = np.asarray(cross["positions"])
    require(np.array_equal(points[1], plan["starts"][0]), "Unexpected branch center")
    control, offsets = {}, {}
    for r in selected.pilot.continuation.read_rows(PAIR):
        if r["event"] == "batch":
            target = offsets if r["stage"] == "derivative" else control
            positions = r["positions"]
        if r["event"] == "resolved":
            selected.paired.trial.accept(positions, r, target)
    center = np.array(list(control)[1])
    for i, p in enumerate(points):
        control[tuple(p)] = tuple(np.array([g[k][i] for g in groups]) for k in ("prediction", "response"))
    require(len(control) == 10 and len(offsets) == 4, "Changed paired coordinates")
    return plan, cross, center, {**control, **offsets}, archive


def compare(plan, bank, probes):
    """Use automatic differentiation, an independent analytic score and fresh spectra."""
    y, sigma = map(jnp.asarray, (plan["observed"], plan["sigma"]))
    analytic = selected.paired.likelihood(plan)
    origin = np.array(plan["starts"][0])
    slope = np.asarray(plan["gradient"])
    diag = marginal.RceLogProbDiagnostics(0, 0, 0)

    def combine(f, eta):
        a, b = likelihood.log_likelihood(f, y, sigma)
        result, d = marginal.marginalize((a, diag), (b, diag), eta)
        return result, d.status

    evaluate = jax.jit(jax.value_and_grad(combine, (0, 1), has_aux=True))
    differences, reversed_errors = [], []
    for p, (f, j) in bank.items():
        eta = plan["test_log_odds"] + slope@(np.array(p)-origin)
        value, score = analytic(np.asarray(p), f, j)
        (actual, status), (df, de) = evaluate(f, eta)
        gradient = np.einsum("bi,bij->j", df, j) + float(de)*slope
        error = np.max(abs(gradient-score)/(1.+abs(score)))
        require(status == 0 and abs(float(actual)-value) < 1.e-8 and error < 1.e-8, "Invalid mixture")
        differences.append(float(error))
        (rev, ok), (dr, de) = evaluate(f[::-1], -eta)
        swapped = np.einsum("bi,bij->j", dr, j[::-1]) - float(de)*slope
        reverse_error = max(abs(float(rev)-value), np.max(abs(swapped-score)/(1.+abs(score))))
        require(ok == 0 and reverse_error < 1.e-8, "Sensitivity to branch labels")
        reversed_errors.append(float(reverse_error))

    checks = []
    for x, a, b, d, h in probes:
        expected = float(analytic(x, *bank[tuple(x)])[1]@d)
        measured = (analytic(b, *bank[tuple(b)])[0]-analytic(a, *bank[tuple(a)])[0])/(2.*h)
        ratio = abs(measured-expected)/(.005+.005*abs(expected))
        checks.append(dict(direction=d.tolist(), half_width=float(h), predicted=expected, measured=measured,
                           scaled_score_error=ratio, passed=bool(ratio <= 1.)))
    f = bank[tuple(origin)][0]
    values = np.asarray(likelihood.log_likelihood(f, y, sigma))
    eta = plan["test_log_odds"]
    weight = float(expit(eta+values[1]-values[0]))
    return dict(log_odds=eta, gradient=slope.tolist(), weight_prior_10=weight,
                weight_term=((weight-expit(eta))*slope).tolist(), errors=checks,
                max_ad_score_error=max(differences), max_relabel_error=max(reversed_errors),
                passed=all(c["passed"] for c in checks))


def analyze():
    settings, cross, center, bank, archive = inputs()
    a, x, b = np.array(cross["positions"])
    h = (b[0]-a[0])/2
    probes = [(x, a, b, np.eye(3)[0], h)]
    points = selected.paired.trial.probe_set(center)
    for i, w in enumerate((1.e-4, 5.e-5)):
        probes.append((center, *points[2*i:2*i+2], np.array([.4, -.3, .2]), w))
    y, s = map(np.asarray, (settings["observed"], settings["sigma"]))
    require(jax.config.x64_enabled and np.array_equal(x-h*np.eye(3)[0], a)
            and np.array_equal(x+h*np.eye(3)[0], b), "Changed stencil")
    f, j = bank[tuple(x)]
    r = (y-f)/s
    chi = np.sum(r*r, axis=1)
    contrast = float((chi[1]-chi[0])/2)
    gap = float(((f[0]-f[1])/s)@np.mean(r, axis=0))
    require(abs(gap-contrast) < 1.e-8, "Unpaired likelihoods")
    trials = dict(equal=dict(settings, test_log_odds=0., gradient=[0., 0., 0.]), varying=settings,
                  balanced=dict(settings, test_log_odds=contrast))
    results = {k: compare(v, bank, probes) for k, v in trials.items()}
    require(abs(results["balanced"]["weight_prior_10"]-.5) < 1.e-8, "Unbalanced stress test")
    return dict(schema="exojax.p7-observed-odds/1", archive=archive, chi_square=chi.tolist(),
                position=x.tolist(), derivative_position=center.tolist(), branches=settings["branches"],
                log_likelihood_18_minus_10=contrast, distance_sigma=float(np.linalg.norm((f[0]-f[1])/s)),
                component_scores=np.einsum("bi,bij->bj", r/s, j).tolist(), switch=cross["check"],
                historical_indices=cross["historical_indices"], paired_positions=len(bank), trials=results,
                passed=all(m["passed"] for m in results.values()), physical_prior_calibrated=False,
                scope="Conditional 121-bin scores on measured pairs. Equal odds, synthetic odds and a balancing stress test fixed at the center. No branch selection or posterior.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze()
    print(result["chi_square"], result["log_likelihood_18_minus_10"], result["switch"])
    for name, record in result["trials"].items():
        print(name, record["weight_prior_10"], record["max_ad_score_error"],
              [c["scaled_score_error"] for c in record["errors"]])
    if args.output:
        with args.output.open("x") as stream:
            print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=stream)
