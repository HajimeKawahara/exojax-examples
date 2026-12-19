"""Compare the physical trials used to start the conditional P7 experiment.

The test keeps every visited position. A shared physical input must give
the same spectrum and total response across different numerical settings.
The prior predictions come from their own designated initial profiles.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT/"mceg/studies/wasp18b"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def samples(rows):
    return {tuple(p): (np.array(f), np.array(j)) for row in rows if row["event"] == "resolved"
            for p, f, j in zip(row["points"], row["prediction"], row["response"], strict=True)}


def compare(left, right, s):
    common = sorted(left.keys() & right.keys())
    require(len(common) >= 3, "Missing matched starts")
    bins, slopes = [], []
    for key in common:
        f, j = left[key]
        g, k = right[key]
        require(f.shape == g.shape == s.shape and j.shape == k.shape == (len(s), 3),
                "Mismatched responses")
        bins.append(np.max(abs((f-g)/s)))
        slopes.append(np.linalg.norm((j-k)/s[:, None], axis=0) /
                      np.maximum(1., np.linalg.norm(j/s[:, None], axis=0)))
    return dict(common=len(common), maximum_bin_sigma=float(np.max(bins)),
                relative_response=np.max(slopes, axis=0).tolist(),
                passed=bool(np.max(bins) < 1.e-6 and np.max(slopes) < 1.e-4))


def chain(rows, report):
    settings = rows[0]["settings"]
    runs = rows[-1]["runs"]
    bank = samples(rows)
    require(report["candidate_data"] and report["numerical_replay_passed"] and report["prefix_identical"]
            and len(runs) == len(settings["starts"]) == 3 and settings["draws"] == 6
            and len(bank) == report["independent_states"] and set(bank) == {tuple(p) for r in runs for p in r["visited"]},
            "Incomplete six-draw comparison")
    total = sum(len(r["visited"]) for r in runs)
    for r, trees in zip(runs, report["trajectories"], strict=True):
        last = r["events"][-1]
        require(last["event"] == "complete" and last["counts"]["ACCEPTED"] == last["evaluations"]
                == sum(last["counts"].values()) == len(r["visited"]) == 1+sum(t["steps"] for t in trees),
                "Unaccounted evaluation")
    require(total == report["calls"], "Incorrect call count")
    return dict(calls=total, positions=len(bank), moving=report["moving_draws"],
                limited=report["depth_limited_draws"], unique=[r["unique_draws"] for r in report["chains"]],
                divergences=sum(r["divergences"]+r["warmup_divergences"] for r in report["chains"]),
                maximum_balance=report["maximum_balance"], maximum_defect=report["maximum_defect"],
                parameters=report["parameters"]), bank


def check(adaptive, fixed):
    from hashlib import sha256

    archive = {}

    def pin(file):
        key = str(file.resolve().relative_to(ROOT))
        digest = sha256(file.read_bytes()).hexdigest()
        require(archive.setdefault(key, digest) == digest, "Changed input")
        return file

    def source(name):
        d = json.loads(pin(STUDY/(name+".json")).read_text())
        for k, digest in d["archive"].items():
            require(archive.setdefault(k, digest) == digest, "Different records")
        return d

    pin(Path(__file__))
    one, two = source("extended"), source("fixed_6")
    anchors, fit = source("bank"), source("recovery")
    pilot, offsets = source("pilot"), [source("scores_"+n) for n in ("conditional", "fixed")]
    require(anchors["full_design"] and anchors["differences_passed"] and fit["passed"]
            and len(fit["results"]) == 2 and all(r["passed"] and len(r["runs"]) == 3 for r in fit["results"])
            and pilot["numerical_replay_passed"] and all(o["passed"] for o in offsets), "Missing controls")

    def raw(file, proof):
        key = str(file.resolve().relative_to(ROOT))
        require(key in proof["archive"] and proof["archive"][key] == archive[key], "Wrong physical receipt")
        return list(map(json.loads, pin(file).read_text().splitlines()))

    left, right = raw(adaptive, one), raw(fixed, two)
    a, b = (r[0]["settings"] for r in (left, right))
    require(all(a[k] == b[k] for k in ("lower", "upper", "sigma", "observed", "starts"))
            and (a["warmup"], b["warmup"], a["max_depth"], b["max_depth"]) == (1, 0, 2, 8)
            and not set(a["seeds"]) & set(b["seeds"]), "Unequal target or reused stream")
    y, s = np.array(a["observed"]), np.array(a["sigma"])
    require(y.shape == s.shape == (121,) and np.isfinite(y).all() and np.all(s > 0.), "Invalid data")
    prior = [raw(ROOT/f"results/rce_p7_bank_2026_12_15_{i}.jsonl", anchors) for i in range(3)]
    meta = left[0]["report"]
    for rows in [right, *prior]:
        require(all(meta[k] == rows[0]["report"][k] for k in ("manifest", "prior_lower", "prior_upper",
                    "sigma", "runtime", "internal_flux", "observation_sha256")), "Different atmosphere or reduction")
    table = samples(list(itertools.chain.from_iterable(prior)))
    points = [r["parameters"] for rows in prior for r in rows if r["event"] == "root" and r["step"] == 0.]
    axes = [np.unique(v) for v in np.asarray(points).T]
    require(len(table) == 45 and len(points) == 27 and set(map(tuple, points)) == set(itertools.product(*axes))
            and all(len(x) == 3 and x[0] == lo and x[-1] == hi for x, lo, hi in zip(axes, a["lower"], a["upper"])),
            "Incomplete discrete prior prediction")
    f = np.array([table[tuple(p)][0] for p in points])
    chi = np.sum(((f-y)/s)**2, axis=1)
    require(np.isfinite(chi).all(), "Invalid prediction")
    diag, left_bank = chain(left, one)
    deep, right_bank = chain(right, two)
    common = np.array(sorted(left_bank.keys() & right_bank.keys()))
    require(len(common) >= 3 and all(np.min(np.max(abs(common-p), axis=1)) < 1.e-14 for p in a["starts"]),
            "Unmatched initial positions")
    replay = compare(left_bank, right_bank, s)
    return dict(schema="exojax.conditional-start/1", archive=archive, observation=meta["observation_sha256"],
                axes=[x.tolist() for x in axes], prior_chi_square=chi.tolist(), starts=a["starts"],
                bins_inside_span=int(np.sum((f.min(0) <= y) & (y <= f.max(0)))),
                comparison=replay, adaptive=diag, fixed=deep, continuous_support_verified=False,
                posterior_established=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adaptive", type=Path)
    parser.add_argument("fixed", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = check(args.adaptive, args.fixed)
    with args.output.open("x") as out:
        print(json.dumps(result, allow_nan=False, sort_keys=True, indent=2), file=out)
    print(result["comparison"], result["bins_inside_span"])
