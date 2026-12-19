"""Audit physical starts and observed directional scores before sampling."""

import argparse
import json
from pathlib import Path

import numpy as np

import analyze_rce_p7_bank_2026_12_15 as controls
import measure_rce_p7_candidate_2026_12_15 as run
from measure_rce_p7_candidate_2026_12_15 import ROOT, pin, require, verify


def comparison(tested, reference, *, exact):
    diff = float(np.max(abs(np.asarray(tested["temperature"])-reference["temperature"])))
    delta = np.asarray(tested["temperature_response"])-reference["temperature_response"]
    scaled = float(np.max(abs(delta)/(.005+.005*abs(np.array(reference["temperature_response"])))))
    mask = tested["native"]["convective_mask"] == reference["native"]["convective_mask"]
    same = all(tested[k] == reference[k] for k in ("native", "jacobian", "temperature_response", "path"))
    return dict(temperature_difference_K=diff, scaled_response_difference=scaled, mask_equal=mask,
                identical=same, passed=bool(mask and diff <= .05 and scaled <= 1. and (same or not exact)))


def differences(center, probes, y, s):
    t, f = (np.array(center[k]) for k in ("temperature", "prediction"))
    dt = center["temperature_response"] @ run.DIRECTION
    df = center["response"] @ run.DIRECTION
    expected = float(((y-f)/s)@(df/s))

    def vector(row):
        delta = (row["prediction"]-f)/s
        return np.r_[row["temperature"]-t, delta, ((y-f)/s-.5*delta)@delta]

    checks = []
    for h, m, p in zip(run.STEPS, probes[::2], probes[1::2], strict=True):
        result = (vector(p)-vector(m))/(2*h)
        a = np.max(abs(result[:len(t)]-dt)/(.005+.005*abs(dt)))
        b = np.linalg.norm(result[len(t):-1]-df/s)/max(1., np.linalg.norm(df/s))
        c = abs(result[-1]-expected)/(.005+.005*abs(expected))
        mask = all(r["native"]["convective_mask"] == center["native"]["convective_mask"] for r in (m, p))
        checks.append(dict(step=h, same_mask=mask, temperature_scaled=float(a), spectrum_relative=float(b),
                           score_scaled=float(c), expected_score=expected, measured_score=float(result[-1]),
                           passed=bool(mask and a <= 1. and b <= .005 and c <= 1.)))
    return checks


def analyze(path, partial=False):
    meta, data, anchors, files, previous = run.inputs()
    y, s = map(np.asarray, (data["observed"], data["uncertainty"]))
    original, _, _ = run.bank.inputs()
    archive = {}
    for item in [*map(pin, [__file__, path, controls.audit.__file__, controls.__file__, *controls.energy.FILES]),
                 *files, meta["manifest"]]:
        key = str(verify(item).relative_to(ROOT))
        require(archive.setdefault(key, item["sha256"]) == item["sha256"], "Changed input")
    rows = iter(map(json.loads, path.read_text().splitlines()))
    first = next(rows)
    report = first["report"]
    require(first["event"] == "model" and report["inputs"] == files and report["gas_binding_restored"]
            and all(meta[k] == report[k] for k in ("runtime", "manifest", "sigma", "parameters", "internal_flux",
                   "prior_lower", "prior_upper", "observation_sha256")), "Changed P7 model")
    seeds, seen, states = {}, {}, []
    chi = [float(np.sum(((previous[1]-y)/s)**2))]

    def check(i, p, role):
        if i not in seeds:
            row = next(rows)
            x, u, mask = run.bank.seed(anchors[i])
            q, j = map(np.asarray, (row["q"], row["matrix"]))
            saved = anchors[i]["state"]
            require(row["event"] == "anchor" and row["index"] == i and
                    np.max(abs(q[:33]+report["internal_flux"]-saved["radiative_flux"])) <= .001 and
                    np.max(abs(q[33:]-saved["stability_residual"])) <= 1.e-8, "Changed anchor")
            seeds[i] = x, u, q, j, mask
        r = next(rows)
        require(r["role"] == role and r["index"] == i, "Unexpected root")
        item = controls.audit.root(r, p, seeds[i], report["internal_flux"])
        item.update(seed=i, role=role, energy=controls.energy.rates(r, original))
        states.append(item)
        return r

    try:
        for stage in range(4):
            b = next(rows)
            if stage < 3:
                point = run.location(meta, data, previous)
                points = point[None, :]
            else:
                points = run.stencil(point)
            require(b["event"] == "batch" and b["stage"] == stage and np.array_equal(b["points"], points)
                    and np.all((points > meta["prior_lower"]) & (points < meta["prior_upper"])), "Changed requests")
            batch = [check(0, p, "location" if stage < 3 else "probe") for p in points]
            d = next(rows)
            require(d["event"] == "resolved" and np.array_equal(d["points"], points), "Unpaired responses")
            run.pilot.accept(points, d["prediction"], d["response"], d["diagnostics"], seen)
            for r, p in zip(batch, points, strict=True):
                f, j = seen[tuple(p)]
                r.update(prediction=f, response=j)
            if stage < 3:
                center = batch[0]
                previous = point, f, j
                chi.append(float(np.sum(((f-y)/s)**2)))
        alternative = comparison(check(11, point, "alternative"), center, exact=False)
        repeat = comparison(check(0, point, "repeat"), center, exact=True)
        end = next(rows)
    except StopIteration:
        if partial:
            return dict(status="pending", profiles=len(states), evaluations=len(seen), chi_square=chi)
        raise ValueError("Unfinished physical controls") from None
    require(end["event"] == "complete" and end["report"]["inputs"] == files and next(rows, None) is None
            and len(seen) == end["evaluations"] == 7 and not end["hmc_ready"]
            and end["report"]["coefficient_compatibility"]["reads"] == 4*84*8
            and all(end["report"][k]["restored"] for k in ("execution_adapter", "merged_continuation_execution",
                "diffgrid_compatibility", "coefficient_compatibility")), "Incomplete measurements")
    stencils = differences(center, batch, y, s)
    energy = controls.energy.summarize([r["energy"] for r in states])
    scaled = center["response"]/s[:, None]
    u, singular, _ = np.linalg.svd(scaled, full_matrices=False)
    residual = (y-center["prediction"])/s
    return dict(schema="exojax.p7-start/1", archive=archive, states=states, chi_square=chi,
                candidate=point.tolist(), projected_residual=float(np.linalg.norm(u.T@residual)),
                singular_values=singular.tolist(), stencils=stencils, linear_energy=energy,
                alternative=alternative, repeat=repeat, proposed_start_checked=bool(
                    alternative["passed"] and repeat["passed"] and all(v["passed"] for v in stencils)
                    and not energy["unstable"] and chi[-1] < chi[0] and singular[-1] > 0.),
                scope="Conditional P7 initialization checks. No branch probability, posterior or global guarantee.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.path, partial=args.output is None)
    if args.output:
        with args.output.open("x") as stream:
            print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=stream)
    print({k: v for k, v in result.items() if k not in ("archive", "states", "linear_energy")})
