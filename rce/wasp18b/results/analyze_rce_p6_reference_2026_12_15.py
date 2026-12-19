"""Compare the first two NUTS moments with forward-only Gaussian quadrature."""

import argparse
import json
from pathlib import Path

import numpy as np

import analyze_rce_p6_nuts_2026_12_15 as nuts
import measure_rce_p6_reference_2026_12_15 as direct


ROOT, require = direct.ROOT, direct.require
LIMITS = dict(maximum_rule_change=.002, maximum_difference_mcse=4.)


def reference(source, chain, controls, orders):
    head, data = direct.header(chain, controls)
    rows = iter(map(json.loads, source.read_text().splitlines()))
    model = next(rows)
    require(model["event"] == "model" and model["runtime"] == head["metadata"]["runtime"]
            and model["rules"] == list(map(list, direct.RULES)) and model["delta"] == direct.DELTA
            and model["source"] == nuts.digest(Path(direct.__file__)), "Changed reference")
    y, sigma = map(np.array, (data["observed"], data["sigma"]))
    truth, lo, hi = [np.array(head[k]) for k in ("truth", "lower", "upper")]
    records = []

    def points(nodes, n):
        samples = []
        for i, x in enumerate(nodes):
            row = next(rows)
            p = np.asarray(row["theta"])
            require(row["event"] == "point" and row["order"] == n and row["index"] == i
                    and row["margin"] > 1 and 0. <= row["linear_error"] <= 1.
                    and np.all((lo < p) & (p < hi)) and np.max(abs(x-p)) < 1.e-12
                    and np.shape(row["prediction"]) == y.shape and np.isfinite(row["prediction"]).all(),
                    "Missing, invalid or reordered quadrature node")
            records.append(row)
            samples.append(row)
        return samples

    local = points(direct.stencil(truth), 0)
    np.testing.assert_allclose(local[0]["prediction"], data["prediction"], atol=1.e-15, rtol=0.)
    results = []
    for n, scale in direct.RULES[:orders]:
        nodes, weights = direct.rule(local, truth, y, sigma, n, scale)
        samples = points(nodes, n)
        predicted = np.array([row["prediction"] for row in samples])
        x = np.array([row["theta"] for row in samples])
        logw = weights-.5*np.sum(((predicted-y)/sigma)**2, axis=1)
        w = np.exp(logw-logw.max())
        w /= w.sum()
        mean = w@x
        cov = ((x-mean).T*w)@(x-mean)
        sd = np.sqrt(np.diag(cov))
        require(np.min(np.linalg.eigvalsh(cov)) > 0., "Singular quadrature")
        row = dict(order=n, scale=scale, mean=mean.tolist(), covariance=cov.tolist(), sd=sd.tolist())
        if results:
            delta = abs((results[-1]["mean"]-mean)/sd)
            change = abs((results[-1]["covariance"]-cov)/np.outer(sd, sd))
            row.update(maximum_mean_change=float(delta.max()), maximum_covariance_change=float(change.max()))
        results.append(row)
    if orders == len(direct.RULES):
        end = next(rows)
        require(next(rows, None) is None and end["event"] == "complete" and end["points"] == len(records),
                "Incomplete physical measurements")
    return dict(levels=results, minimum_margin=min(row["margin"] for row in records),
                maximum_linear_error=max(row["linear_error"] for row in records),
                distinct_masks=len(set(tuple(row["mask"]) for row in records)), evaluations=len(records))


def compare(samples, measure):
    center = np.array(measure["mean"])
    s = np.asarray(measure["sd"])
    standardized = (samples-center)/s
    corr = measure["covariance"]/np.outer(s, s)
    result = []

    def check(x, expected, indices):
        error = np.asarray(nuts.az.mcse(x, method="mean")).item()
        observed = float(x.mean())
        require(np.isfinite(error) and error > 0., "Unresolved Monte Carlo uncertainty")
        result.append(dict(indices=indices, estimate=observed, reference=float(expected), mcse=error,
                           difference_mcse=float((observed-expected)/error)))

    for i in range(3):
        check(samples[:, :, i], center[i], [i])
        for j in range(i+1):
            check(standardized[:, :, i]*standardized[:, :, j], corr[i, j], [i, j])
    return result


def review(source, paths, controls, summary):
    result = reference(source, paths[0], controls, len(direct.RULES))
    checked = nuts.summarize(paths, controls)
    # zip returns a tuple of chain records. JSON serializes that sequence as an array.
    checked["chains"] = list(checked["chains"])
    require(checked == json.loads(summary.read_text()), "Different sampling report")
    draws = np.array([[r["theta"] for r in map(json.loads, path.read_text().splitlines())
                       if r["event"] == "draw"] for path in paths])
    last = result["levels"][-1]
    comparisons = compare(draws, last)
    maximum = max(abs(r["difference_mcse"]) for r in comparisons)
    movement = max(last["maximum_mean_change"], last["maximum_covariance_change"])
    archive = dict(checked["archive"])
    for p in [source, Path(__file__), Path(direct.__file__), summary]:
        archive[str(p.resolve().relative_to(ROOT))] = nuts.digest(p)
    return dict(schema="exojax.rce-p6-reference/1", archive=archive, quadrature=result, moments=comparisons,
        names=direct.header(paths[0], controls)[0]["names"], maximum_difference_mcse=maximum, limits=LIMITS,
        passed=bool(maximum < LIMITS["maximum_difference_mcse"] and movement < LIMITS["maximum_rule_change"]),
        scope="Three means and six products standardized at the quadrature center. Local integration only.",
        global_mode_coverage_verified=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("paths", type=Path, nargs=4)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = review(args.source, args.paths, args.controls, args.summary)
    if args.output:
        with args.output.open("x") as stream:
            print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=stream)
    print(result["passed"], result["maximum_difference_mcse"], result["quadrature"]["levels"][-1])
