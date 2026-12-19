"""Re-evaluate the measured P7 path under the simultaneous deletion tests.

The reference and all trials use the same diagonal error vector. Changes in
the reported likelihood ratios use the actual spectra, without linearizing
the RCE solution. A second diagnostic projects the changes onto the three
linearized parameter directions at the starting atmosphere.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify

STUDY = ROOT/"mceg/studies/wasp18b"
DELETIONS = "results/rce_p8_timing_2026_12_15.json"


def sensitivity(y, s, center, jac, spectra, groups):
    """Compare exact differences with direct evaluations of both likelihoods."""
    w = jac/s[:, None]
    inv = np.linalg.pinv(w)
    np.testing.assert_allclose(inv@w, np.eye(3), atol=1.e-11)
    scale = np.linalg.norm(inv, axis=1)
    direction = inv/scale[:, None]
    displacement = (spectra-center)/s
    nominal = displacement@((y-center)/s)-.5*np.sum(displacement**2, axis=1)
    rows = []
    for group in groups:
        starts = group["starts"]
        result = dict(length=group["length"], groups=len(starts))
        for key in ("fixed", "refitted"):
            data = np.asarray(group[key])
            shift = (data-y)/s
            normalized = (shift-shift.mean(axis=0))*np.sqrt(1.-1./len(shift))
            projection = shift@direction.T
            influence = shift@displacement.T
            direct = .5*(np.sum(((data-center)/s)**2, axis=1)[:, None]
                        - np.sum(((data[:, None, :]-spectra)/s)**2, axis=2))
            np.testing.assert_allclose(nominal+influence, direct, rtol=1.e-10, atol=1.e-10)
            i, j = np.unravel_index(np.abs(influence).argmax(), influence.shape)
            peak = np.argmax(np.abs(projection), axis=0)
            result[key] = dict(sd_ratios=np.linalg.norm(normalized@direction.T, axis=0).tolist(),
                maximum_parameter_shift_sigma=projection[peak, np.arange(3)].tolist(),
                shift_starts=[starts[p] for p in peak],
                maximum_log_ratio_shift=float(influence[i, j]), trial_index=int(j), start=starts[i],
                log_ratio=float(nominal[j]), changed_log_ratio=float(direct[i, j]),
                sign_changes=int(np.sum(nominal*direct < 0.)), comparisons=int(influence.size))
        rows.append(result)
    return dict(local_scales=scale.tolist(), log_likelihood_ratios=nominal.tolist(), changes=rows)


def analyze(path):
    tables = [STUDY/(s+".json") for s in ("candidate", "conditional", "timing")]
    start, pilot, timing = map(read, tables)
    archive = {}
    for source in (start, pilot, timing):
        for k, v in source["archive"].items():
            require(archive.setdefault(k, v) == v, "Changed physical inputs")
            verify({"path": str(ROOT/k), "sha256": v})
    for f in [*tables, __file__]:
        archive[str(Path(f).relative_to(ROOT))] = pin(f)["sha256"]
    data = read(ROOT/DELETIONS)
    require(DELETIONS in archive and data["external"] == timing["external"] == pilot["observation_sha256"]
            and pilot["candidate_data"] and pilot["numerical_replay_passed"] and start["proposed_start_checked"]
            and pin(path)["sha256"] == pilot["archive"][str(path.resolve().relative_to(ROOT))], "Unpaired data")
    rows = list(map(json.loads, path.read_text().splitlines()))
    plan = rows[0]["settings"]
    y, s = map(np.asarray, (plan["observed"], plan["sigma"]))
    np.testing.assert_allclose(data["spectrum"], y, rtol=0., atol=1.e-12)
    states = [(p, f, j) for r in rows if r["event"] == "resolved"
              for p, f, j in zip(r["points"], r["prediction"], r["response"], strict=True)]
    require(np.array_equal(s, data["sigma"]) and len(y) == 121 and len(states) == pilot["independent_states"]
            and [g["length"] for g in data["rows"]] == [6, 12, 26, 39, 78]
            and sum(len(g["starts"]) for g in data["rows"]) == 867, "Changed observations")
    # The inverse logit can move the center by one unit in the last place.
    origins = [i for i, (p, _, _) in enumerate(states) if max(abs(np.array(p)-start["candidate"])) < 1.e-14]
    require(len(origins) == 1, "Missing measured trajectory center")
    h = origins[0]
    others = [(p, f) for i, (p, f, _) in enumerate(states) if i != h]
    center, jac = map(np.asarray, states[h][1:])
    trial = sensitivity(y, s, center, jac, np.array([f for p, f in others]), data["rows"])
    return dict(trial, schema="exojax.p7-deletions/1", archive=archive,
                center=states[h][0], parameters=[p for p, f in others], parameter_order=timing["parameter_order"],
                scope="The short conditional P7 trajectories at their actual measured positions. Keep the supplied errors fixed.",
                limitations="A single visit with overlapping deletions. The local standard deviations omit prior bounds. No chain is refit or reweighted.",
                changed_observation_model=False, posterior_calibrated=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = analyze(args.source)
    with args.output.open("x") as out:
        print(json.dumps(result, indent=2, allow_nan=False), file=out)
    print(len(result["parameters"]), [r["refitted"]["sd_ratios"] for r in result["changes"]])
