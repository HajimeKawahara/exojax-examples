"""Check discrete P7 prior predictions and inward derivatives at six anchors."""

import argparse
import json
from pathlib import Path

import _rce_p7_energy_2026_12_15 as energy
import numpy as np

import analyze_rce_p7_recovery_2026_12_15 as audit
import measure_rce_p7_bank_2026_12_15 as bank
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify


def differences(values, sigma, y):
    """Use nested second-order inward stencils at the prior faces."""
    center = values[0]
    d = np.asarray(center["direction"])
    dt = np.asarray(center["temperature_response"])@d
    df = np.asarray(center["response"])@d
    t, f = (np.asarray(center[k]) for k in ("temperature", "prediction"))
    expected = (y-f)@(df/sigma**2)
    def changes(sample):
        delta = np.asarray(sample["prediction"])-f
        return np.r_[np.asarray(sample["temperature"])-t, delta, (y-f-.5*delta)@(delta/sigma**2)]

    result = []
    for one, two in zip(values[1:-1], values[2:], strict=True):
        h = one["step"]
        require(two["step"] == 2*h and h > 0., "Changed stencil")
        delta = (4*changes(one)-changes(two))/(2*h)
        err = abs(delta[:len(t)]-dt)/(.005+.005*abs(dt))
        spec = np.linalg.norm((delta[len(t):-1]-df)/sigma)/max(1., np.linalg.norm(df/sigma))
        score = abs(delta[-1]-expected)/(.005+.005*abs(expected))
        masks = all(row["native"]["convective_mask"] == center["native"]["convective_mask"] for row in (one, two))
        result.append(dict(step=h, same_mask=masks, temperature_scaled=float(err.max()), node=int(err.argmax()),
                           spectrum_relative=float(spec), score_scaled=float(score), expected_score=float(expected),
                           finite_difference_score=float(delta[-1]),
                           passed=bool(masks and err.max() <= 1. and spec <= .005 and score <= 1.)))
    return result


def analyze(paths):
    original, anchors, files = bank.inputs()
    config = original["configuration"]
    reference = list(map(json.loads, bank.pilot.controls.REFERENCE.read_text().splitlines()))
    meta, nominal = reference[0]["report"], reference[4]
    sigma = np.asarray(meta["sigma"])
    y = nominal["prediction"][0] + np.random.default_rng(20261014).normal(size=121)*sigma
    widths = np.array(config["prior_upper"])-config["prior_lower"]
    archive, checked, pairs, seen = {}, [], [], {}
    for item in [*map(pin, [__file__, *paths, *energy.FILES]), *files, meta["manifest"]]:
        key = str(verify(item).relative_to(ROOT))
        require(archive.setdefault(key, item["sha256"]) == item["sha256"], "Conflicting evidence")
    for part, path in enumerate(paths):
        rows = iter(map(json.loads, path.read_text().splitlines()))
        first = next(rows)
        report = first["report"]
        require(first["event"] == "model" and report["part"] == part and report["inputs"] == files
                and report["gas_binding_restored"] and report["chemical_retry"] == pin(bank.check.centered.CONTROL)
                and all(report[k] == meta[k] for k in ("runtime", "manifest", "sigma", "parameters",
                    "prior_lower", "prior_upper", "observation_sha256", "internal_flux")), "Changed prior run")
        for indices in bank.GROUPS[part]:
            batch = next(rows)
            group = [(i, anchors[i]) for i in indices]
            design = list(bank.points(config, group))
            positions = np.asarray([r[-1] for r in design])
            require(batch["event"] == "batch" and batch["indices"] == list(indices)
                    and np.array_equal(batch["points"], positions), "Changed grid or direction")
            seeds = {}
            for i, row in group:
                data = next(rows)
                require(data["event"] == "anchor" and data["index"] == i, "Wrong profile")
                x, p, m = bank.seed(row)
                q, matrix = map(np.asarray, (data["q"], data["matrix"]))
                require(np.max(abs(q[:len(x)]+report["internal_flux"]-row["state"]["radiative_flux"])) < .001
                        and np.max(abs(q[len(x):]-row["state"]["stability_residual"])) <= 1.e-8,
                        "Could not reproduce archived anchor")
                seeds[i] = (x, p, q, matrix, m)
            profiles = []
            for i, h, d, point in design:
                r = next(rows)
                state = audit.root(r, point, seeds[i], report["internal_flux"])
                state["energy"] = energy.rates(r, original)
                require(r["step"] == h and r["index"] == i and np.array_equal(d, r["direction"]),
                        "Wrong offset")
                if not h:
                    require(np.array_equal(r["native"]["convective_mask"], seeds[i][-1]), "Changed anchor")
                t = np.asarray(r["temperature"])
                state.update(index=i, step=h, maximum_temperature_change_K=float(np.max(abs(t-np.exp(seeds[i][0])))))
                profiles.append(r)
                checked.append(state)
            evaluated = next(rows)
            require(evaluated["event"] == "resolved" and np.array_equal(positions, evaluated["points"]),
                    "Unpaired spectrum")
            bank.pilot.accept(positions, evaluated["prediction"], evaluated["response"], evaluated["diagnostics"], seen)
            for profile, item in zip(profiles, checked[-len(profiles):], strict=True):
                f, j = seen[tuple(profile["parameters"])]
                profile.update(prediction=f, response=j)
                sv = np.linalg.svd(j/sigma[:, None]*widths, compute_uv=False)
                item["prior_scaled_singular_values"] = sv.tolist()
                item["chi_square_synthetic"] = float(np.sum(((f-y)/sigma)**2))
                if profile["index"] == 0:
                    ref = np.asarray(nominal["response"][0])
                    scaled = np.linalg.norm((j-ref)/sigma[:, None], axis=0)/np.maximum(
                        1., np.linalg.norm(ref/sigma[:, None], axis=0))
                    require(np.max(abs((f-nominal["prediction"][0])/sigma)) < 1.e-6
                            and np.max(scaled) < 1.e-4, "Changed nominal observation")
            if len(indices) == 1:
                pairs.append(dict(index=indices[0], checks=differences(profiles, sigma, y)))
        done = next(rows)
        require(done["event"] == "complete" and next(rows, None) is None and done["report"]["inputs"] == files
                and done["evaluations"] == 15 and not done["hmc_ready"] and all(done["report"][k]["restored"]
                    for k in ("execution_adapter", "merged_continuation_execution", "diffgrid_compatibility",
                              "coefficient_compatibility")), "Incomplete prior part")
    require(0 < len(paths) <= len(bank.GROUPS) and len(checked) == len(seen) == 15*len(paths),
            "Invalid prior coverage")
    comparisons = [r for entry in pairs for r in entry["checks"]]
    return dict(schema="exojax.p7-discrete-prior/1", archive=archive, states=checked, probes=pairs,
        linear_energy=energy.summarize([r["energy"] for r in checked]),
        initial_stalls=read(bank.CONTROL)["initial_stalls"], distinct_anchors=sum(r["step"] == 0. for r in checked),
        full_design=len(paths) == len(bank.GROUPS), differences_passed=all(r["passed"] for r in comparisons),
        maximum_temperature_scaled=max(r["temperature_scaled"] for r in comparisons),
        maximum_spectrum_relative=max(r["spectrum_relative"] for r in comparisons),
        maximum_score_scaled=max(r["score_scaled"] for r in comparisons),
        scope="Anchored discrete checks only. No continuous branch selection or observation fit.",
        continuous_support_verified=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = analyze(args.paths)
    if args.output:
        require(data["full_design"], "Incomplete study record")
        with args.output.open("x") as stream:
            print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False), file=stream)
    print({k: v for k, v in data.items() if not isinstance(v, (dict, list))})
