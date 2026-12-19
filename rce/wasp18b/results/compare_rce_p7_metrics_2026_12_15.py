"""Choose and independently test fixed NUTS settings in the linear control.

Compare mass matrices built before seeing any trajectory, holding the
atmospheric sensitivity, priors, data, initial positions and seeds fixed.
Reserve three fresh random streams for a separate validation experiment.
"""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

import check_rce_p7_linear_2026_12_15 as original
from check_rce_p7_linear_2026_12_15 import DRAWS, ROOT, SOURCE, require, sha256

LINEAR = SOURCE.with_name("linear.json")
SPECTRUM = ROOT/"results/rce_p7_linear_2026_12_15.jsonl"
TRIALS = ROOT/"results/rce_p7_metrics_2026_12_15_trials.json"
RATES = (.24, .32, .4, .48)
FRESH = [20261231, 20270101, 20270102]


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def setup(validation):
    verified, ref = read(LINEAR), read(SOURCE)["rows"][0]
    archive = verified["archive"].copy()
    for item in (LINEAR, Path(__file__).resolve()):
        archive[str(item.relative_to(ROOT))] = digest(item)
    require(str(SPECTRUM.relative_to(ROOT)) in archive and str(SOURCE.relative_to(ROOT)) in archive
            and all(digest(ROOT/k) == v for k, v in archive.items()), "Changed control")
    with SPECTRUM.open() as handle:
        head = json.loads(handle.readline())
    settings = head["settings"]
    lower, upper = map(np.asarray, (settings["lower"], settings["upper"]))
    w = np.array(head["jacobian"])/np.array(settings["sigma"])[:, None]
    a = np.asarray(ref["box_mean"])
    b = (a-lower)*(upper-a)/(upper-lower)
    fisher = np.linalg.inv((w*b).T@(w*b)+np.diag(2.*b/(upper-lower)))
    # Construct a logit covariance from an independent rejection draw.
    x = np.random.default_rng(20261228).multivariate_normal(
        ref["linear_estimate"], ref["unconstrained_covariance"], 131072)
    ok = x[np.all((lower < x) & (x < upper), axis=1)]
    require(len(ok) > 40000 and np.max(abs((ok.mean(axis=0)-a)/ref["box_sd"])) < .05,
            "Insufficient independent samples")
    matrices = dict(mean=fisher, covariance=np.cov(np.log((ok-lower)/(upper-ok)).T))
    if validation:
        d = read(TRIALS)
        archive[str(TRIALS.relative_to(ROOT))] = digest(TRIALS)
        for k, v in d["archive"].items():
            require(digest(ROOT/k) == v, "Training evidence changed")
            archive[k] = v
        selected = select(d["candidates"])
        require(selected == d["selected"] and selected, "No admissible settings")
        settings["seeds"] = FRESH
        cases = [(selected["method"],selected["step"],h) for h in (2,8)]
    else:
        cases = list(product(matrices, RATES, (2, 5)))
    return head, ref, cases, {k:v.tolist() for k,v in matrices.items()}, archive


def select(candidates):
    """Rank eligible settings by the higher cost of the two depth limits."""
    costs = []
    for method, rate in product(("mean", "covariance"), RATES):
        pair = [q for q in candidates if q["method"] == method and q["step"] == rate]
        require([q["depth"] for q in pair] == [2, 5], "Unpaired controllers")
        if all(t["stable"] for t in pair) and not pair[1]["limited"]:
            costs.append(dict(method=method, step=rate, cost=max(t["cost"] for t in pair)))
    return min(costs, key=lambda row:row["cost"]) if costs else None


def run(path, validation):
    import linear_control
    import nuts
    head, _, cases, matrices, archive = setup(validation)
    s = head["settings"]
    density = linear_control.density(head["point"], head["spectrum"], head["jacobian"], s["observed"], s["sigma"])
    with path.open("x") as out:
        def save(row):
            print(json.dumps(row, allow_nan=False), file=out, flush=True)

        save(dict(event="design", archive=archive, matrices=matrices, cases=cases, seeds=s["seeds"]))
        for method, rate, cap in cases:
            save(dict(event="case", method=method, step=rate, cap=cap))
            for i, start in enumerate(s["starts"]):
                seed = s["seeds"][i]
                save(dict(event="chain", warmup=0, depth=cap, index=i, draws=DRAWS, seed=seed))
                nuts.run_chain(density, s["lower"], s["upper"], start, seed=seed, draws=DRAWS,
                               warmup=0, max_depth=cap, inverse_mass=matrices[method], step_size=rate,
                               target_accept=s["target_accept"], report=save)
            print(method, rate, cap, flush=True)
        save(dict(event="complete", cases=len(cases)))


def review(path, validation):
    import arviz as az
    import analyze_rce_p6_reference_2026_12_15 as reference
    head, ref, cases, matrices, archive = setup(validation)
    rows = iter(map(json.loads, path.read_text().splitlines()))
    design = next(rows)
    require(design["event"] == "design" and design["archive"] == archive and design["seeds"] == head["settings"]["seeds"]
            and list(map(tuple, design["cases"])) == cases, "Changed design")
    for key in matrices:
        np.testing.assert_allclose(design["matrices"][key], matrices[key], rtol=1.e-10, atol=1.e-13)
    archive[str(path.resolve().relative_to(ROOT))] = digest(path)
    results = []
    for name, step, cap in cases:
        require(next(rows) == dict(event="case", method=name, step=step, cap=cap), "Missing settings")
        arrays, records = zip(*(original.load_chain(rows, head, i, 0, cap) for i in range(3)))
        require(all(r["step_size"] == step for r in records), "Changed step size")
        x = np.asarray(arrays)
        moments = reference.compare(x, dict(mean=ref["box_mean"], sd=ref["box_sd"],
                                            covariance=np.asarray(ref["box_covariance"])))
        test = (x[:, :, 1] < original.THRESHOLD).astype(float)
        prob = (test.mean()-head["probability"])/np.asarray(az.mcse(test, method="mean")).item()
        error = max(abs(prob), max(abs(v["difference_mcse"]) for v in moments))
        peak = max(float(az.rhat(t, method="rank")) for t in x.transpose(2, 0, 1))
        ess = min(float(az.ess(t, method=m)) for t in x.transpose(2, 0, 1) for m in ("bulk", "tail"))
        div = sum(c["divergences"] for c in records)
        cost = sum(c["retained_cost"] for c in records)
        limited = sum(c["limited"] for c in records)
        stable = not div and peak < 1.01 and ess >= 400 and error < 4. and min(c["bfmi"] for c in records) >= .3
        results.append(dict(method=name, step=step, depth=cap, stable=bool(stable), limited=limited,
            divergences=div, moments=moments, boundary_difference_mcse=prob, maximum_error_mcse=error,
            minimum_ess=ess, maximum_rhat=peak, cost=cost/ess, calls=cost, records=records))
    require(next(rows) == dict(event="complete", cases=len(cases)) and next(rows, None) is None,
            "Unaccounted transitions")
    choice = read(TRIALS)["selected"] if validation else select(results)
    return dict(schema="exojax.linear-metrics/1", archive=archive, validation=validation, selected=choice,
                candidates=results, matrices=design["matrices"], seeds=design["seeds"],
                scope="Fixed step and metric on the bounded linear density. Shallow depth stops do not establish convergence.",
                physical_evaluations=0, warmup=0, draws=DRAWS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output:
        data = review(args.path, args.validation)
        with args.output.open("x") as out:
            print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False), file=out)
        print(data["selected"])
    else:
        run(args.path, args.validation)
