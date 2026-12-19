"""Check the frozen P7 tangent at the exact inputs of both physical pilots."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np

import linear_control
from _rce_wasp18b import spectral_error
from check_rce_p7_linear_2026_12_15 import ROOT, require
from compare_rce_p7_metrics_2026_12_15 import LINEAR, SPECTRUM, digest, read


def compare(head, settings, measurements):
    """The transformed prior is identical at a given position and cancels."""
    p, f, j = map(np.asarray, (head["point"], head["spectrum"], head["jacobian"]))
    lo, hi, y, s, metric = (np.asarray(settings[k]) for k in
        ("lower", "upper", "observed", "sigma", "inverse_mass"))
    require(jax.config.x64_enabled and all(settings[k] == head["settings"][k] for k in
            ("lower", "upper", "observed", "sigma", "starts")), "Different prior, data or starts")
    value = jax.jit(jax.value_and_grad(linear_control.density(p, f, j, y, s), has_aux=True))
    result = []
    for point, (actual, response) in measurements.items():
        x = np.asarray(point)
        require(x.shape == (3,) and np.all((lo < x) & (x < hi)) and actual.shape == (121,)
                and response.shape == (121, 3) and np.isfinite(response).all(), "Invalid comparison")
        predicted = f+j@(x-p)
        r, d, u = (y-predicted)/s, (actual-predicted)/s, (x-lo)/(hi-lo)
        gain = (r-.5*d)@d
        score = response.T@((y-actual)/s**2)
        (approx, status), g = value(x)
        exact = -.5*np.sum(((y-actual)/s)**2+np.log(2*np.pi*s*s))
        require(int(status.status) == 0 and abs(gain-(exact-float(approx))) < 1.e-8, "Changed likelihood")
        np.testing.assert_allclose(g, j.T@(r/s), atol=1.e-8, rtol=1.e-10)
        delta = (score-np.asarray(g))*(hi-lo)*u*(1.-u)
        result.append(dict(parameters=x.tolist(), log_ratio=float(gain), score_change=delta.tolist(),
            metric_norm=float(np.linalg.norm(np.linalg.cholesky(metric).T@delta)),
            **spectral_error(actual, predicted, s)))
    return result


def review(conditional, fixed):
    archive = {}

    def register(path, expected=None):
        key = str(path.relative_to(ROOT))
        actual = digest(path)
        require((expected is None or expected == actual) and archive.setdefault(key, actual) == actual,
                "Stale pilot or linear reference")
        return key

    def evidence(path):
        register(path)
        data = read(path)
        for key, expected in data["archive"].items():
            register(ROOT/key, expected)
        return data

    for p in (Path(__file__).resolve(), Path(linear_control.__file__),
              ROOT/"examples/_rce_wasp18b.py", ROOT/"tools/rce/likelihood.py"):
        register(p)
    record = evidence(LINEAR)
    require(record["physical_evaluations"] == 0 and str(SPECTRUM.relative_to(ROOT)) in record["archive"],
            "Different tangent")
    with SPECTRUM.open() as f:
        head = json.loads(f.readline())
    results = {}
    for name, source in (("conditional", conditional), ("fixed", fixed)):
        data = evidence(LINEAR.with_name(name+".json"))
        require(data["numerical_replay_passed"] and data["candidate_data"]
                and register(source.resolve()) in data["archive"], "Missing measured paths")
        raw = list(map(json.loads, source.read_text().splitlines()))
        # Both pilot audits replace the observed vector with the input digest.
        # Check the digest and compare the unabridged vector with the tangent.
        settings = raw[0]["settings"]
        require({k: v for k, v in settings.items() if k != "observed"} == data["settings"]
                and raw[0]["report"]["observation_sha256"] == data["observation_sha256"]
                and raw[-1]["event"] == "complete",
                "Different trajectory")
        measurements = {}
        for r in raw:
            if r["event"] == "resolved":
                for x, f, j in zip(r["points"], r["prediction"], r["response"], strict=True):
                    require(tuple(x) not in measurements, "Duplicate position")
                    measurements[tuple(x)] = np.asarray(f), np.asarray(j)
        keys = {tuple(p) for t in raw[-1]["runs"] for p in t["visited"]}
        require(len(keys) == data["independent_states"] and keys == set(measurements),
                "Missing measured spectrum")
        rows = compare(head, settings, measurements)
        chosen = [tuple(r["theta"]) for t in raw[-1]["runs"] for r in t["events"] if r["event"] == "draw"]
        for r in rows:
            r["retained"] = chosen.count(tuple(r["parameters"]))
        require(sum(r["retained"] for r in rows) == 3*data["settings"]["draws"], "Missing draw")
        results[name] = rows
    return dict(schema="exojax.p7-tangent/1", archive=archive, states=results,
        scope="All measured pilot positions, including initial, warmup and discarded points. Count each pilot separately.",
        unit="Log likelihood of the nonlinear response minus that of the tangent at identical inputs.",
        within_budget=all(r["passed"] for group in results.values() for r in group), sampler_changed=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("conditional", type=Path)
    parser.add_argument("fixed", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = review(args.conditional, args.fixed)
    with args.output.open("x") as out:
        print(json.dumps(report, sort_keys=True, allow_nan=False, indent=2), file=out)
    for key, group in report["states"].items():
        print(key, len(group), sum(not r["passed"] for r in group), max(r["weighted_norm"] for r in group))
