"""Replay the P7 switch experiments and contrast the historic seed policy."""

import argparse
import json
from pathlib import Path

import numpy as np

import analyze_rce_p7_bank_2026_12_15 as checks
import measure_rce_p7_switch_2026_12_15 as trial
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify


def difference(rows, y, sigma):
    lo, c, hi = rows
    d, gap = np.asarray(c["direction"]), hi["step"]-lo["step"]
    require(abs(lo["step"]+hi["step"]) <= 1.e-15 and gap > 0. and c["step"] == 0., "Invalid triplet")
    t = (np.asarray(hi["temperature"])-lo["temperature"])/gap
    f = (hi["f"]-lo["f"])/gap
    g = ((y-(hi["f"]+lo["f"])/2.)/sigma)@(f/sigma)
    dt = np.asarray(c["temperature_response"])@d
    df = c["j"]@d
    dg = ((y-c["f"])/sigma)@(df/sigma)
    a = float(np.max(abs(t-dt)/(.005+.005*abs(dt))))
    b = float(np.linalg.norm((f-df)/sigma)/max(1., np.linalg.norm(df/sigma)))
    e = float(abs(g-dg)/(.005+.005*abs(dg)))
    same = all(r["native"]["convective_mask"] == c["native"]["convective_mask"] for r in rows)
    return dict(temperature_scaled=a, spectrum_relative=b, score_scaled=e, same_mask=same,
                measured_score=float(g), expected_score=float(dg), passed=same and a <= 1. and b <= .005 and e <= 1.)


def analyze(paths):
    saved, anchors, files = trial.inputs()
    spectra = read(trial.EXPERIMENTS[3])
    obs = spectra["observation"]
    y, s = map(np.asarray, (obs["fp_fs"], obs["uncertainty"]))
    reference = trial.bank.pilot.controls.REFERENCE
    meta = json.loads(reference.read_text().splitlines()[0])["report"]
    require(s.shape == y.shape == (121,) and meta["sigma"] == s.tolist()
            and obs["sha256"] == meta["observation_sha256"], "Inconsistent observation")
    require(0 < len(paths) <= len(trial.GROUPS), "Wrong part count")
    archive, states, groups = {}, [], {}
    for item in [*files, meta["manifest"], *map(pin, [__file__, checks.__file__, checks.audit.__file__,
            *checks.energy.FILES, *paths, reference])]:
        key = str(verify(item).relative_to(ROOT))
        require(archive.setdefault(key, item["sha256"]) == item["sha256"], "Changed evidence")
    selected = {r["name"]: r for file in trial.EXPERIMENTS[:2] for r in read(file)["runs"]}
    closest, errors = {}, []
    for part, path in enumerate(paths):
        seen = {}
        rows = iter(map(json.loads, path.read_text().splitlines()))
        first = next(rows)
        report = first["report"]
        require(first["event"] == "model" and report["part"] == part and report["inputs"] == files
                and report["scope"] == trial.SCOPE and report["gas_binding_restored"]
                and report["chemical_retry"] == pin(trial.bank.check.centered.CONTROL)
                and all(report[k] == meta[k] for k in ("runtime", "manifest", "sigma", "parameters",
                    "prior_lower", "prior_upper", "observation_sha256", "internal_flux")), "Changed run")
        for indices in trial.GROUPS[part]:
            group = [(i, anchors[i]) for i in indices]
            design = list(trial.points(saved["configuration"], group))
            b = next(rows)
            require(b["event"] == "batch" and b["indices"] == list(indices)
                    and np.array_equal(b["points"], [r[-1] for r in design]), "Changed batch")
            seeds = {}
            for i, row in group:
                a = next(rows)
                x, p, mask = trial.bank.seed(row)
                q = np.asarray(a["q"])
                require(a["event"] == "anchor" and a["index"] == i and i not in groups and
                        np.max(abs(q[:33]+report["internal_flux"]-row["state"]["radiative_flux"])) < .001
                        and np.max(abs(q[33:]-row["state"]["stability_residual"])) <= 1.e-8, "Changed reference")
                groups[i] = []
                seeds[i] = x, p, q, np.asarray(a["matrix"]), mask
            local = []
            for i, h, d, p in design:
                r = next(rows)
                v = checks.audit.root(r, p, seeds[i], report["internal_flux"])
                require(r["index"] == i and r["step"] == h and np.array_equal(r["direction"], d)
                        and (h or np.array_equal(r["native"]["convective_mask"], seeds[i][-1])), "Changed root")
                name = anchors[i]["points"][len(groups[i])]["name"]
                previous = selected[name]["state"]
                t = np.r_[previous["temperature"], previous["bottom_temperature"]]
                change = float(np.max(abs(t-r["temperature"])))
                same = previous["convective_mask"] == r["native"]["convective_mask"]
                if same and change <= .05:
                    require(name not in closest, "Ambiguous replay")
                    closest[name] = i
                v.update(index=i, point=name, selected_difference_K=change, mask_equal=same,
                         energy=checks.energy.rates(r, saved))
                groups[i].append(r)
                states.append(v)
                local.append((r, v))
            z = next(rows)
            require(z["event"] == "resolved" and z["points"] == b["points"], "Wrong spectral inputs")
            trial.bank.pilot.accept(z["points"], z["prediction"], z["response"], z["diagnostics"], seen)
            for r, v in local:
                f, j = seen[tuple(r["parameters"])]
                r.update(f=f, j=j)
                v["chi_square"] = float(np.sum(((y-f)/s)**2))
                if v["index"] in (0, 4) and not r["step"]:
                    ref = spectra["runs"][v["index"]//4]
                    df = float(np.max(abs(f-ref["prediction"])/s))
                    dj = float(np.max(np.linalg.norm((j-ref["spectral_jacobian"])/s[:, None], axis=0)
                                      /np.maximum(1., np.linalg.norm(j/s[:, None], axis=0))))
                    require(df <= 1.e-5 and dj < .005, "Changed branch spectrum")
                    errors.append(dict(index=v["index"], sigma=df, response=dj))
        end = next(rows)
        require(end["event"] == "complete" and end["report"]["inputs"] == files
                and end["report"]["scope"] == trial.SCOPE and all(end["report"][k]["restored"] for k in
                    ("execution_adapter", "merged_continuation_execution", "diffgrid_compatibility",
                     "coefficient_compatibility")) and not end["hmc_ready"] and next(rows, None) is None
                and end["evaluations"] == len(seen) == (12, 9, 12)[part], "Incomplete measurements")
    tests = {i: difference(rows, y, s) for i, rows in groups.items() if i < 7}
    cross = None
    if 4 in groups:
        first, second = groups[0], groups[4]
        policy = [closest[f"switch_0_1/{i:+}"] for i in (-1, 0, 1)]
        require(policy == [4, 4, 0], "Unexpected historic selection")
        dist = [float(np.linalg.norm((a["f"]-b["f"])/s)) for a, b in zip(first, second, strict=True)]
        cross = dict(positions=[r["parameters"] for r in first], distances_sigma=dist,
                     historical_indices=policy, check=difference([second[0], second[1], first[2]], y, s))
    full = len(paths) == len(trial.GROUPS)
    if full:
        require(set(closest) == set(selected) and len(states) == 33 and len(tests) == 7, "Unmatched history")
    return dict(schema="exojax.p7-switch/1", archive=archive, scope=trial.SCOPE,
                states=states, reproduced=closest, differences=tests, cross=cross, comparison=errors,
                consistent_on_fixed_anchors=all(r["passed"] for r in tests.values()), full_design=full,
                energy=checks.energy.summarize([r["energy"] for r in states]), continuous_prior_certified=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.paths)
    if args.output:
        require(result["full_design"], "Incomplete study record")
        with args.output.open("x") as stream:
            print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=stream)
    print(result["differences"], result["cross"], len(result["reproduced"]))
