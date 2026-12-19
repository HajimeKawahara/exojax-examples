"""Check a finite set of nonlinear likelihood ratios on held out injections.

The two short physical paths define a fixed set of alternatives. All noise
models are trained on the two out of eclipse pools. Each test uses a maximum
over the same alternatives, so the comparison unit is one simulated visit.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import check_rce_p7_totality_2026_12_15 as held
from check_rce_p7_totality_2026_12_15 import (
    ROOT, STUDY, DRAWS, LENGTHS, SIDES, pin, read, require, verify,
)


N = 32768
SEED = 20270113


def alternatives(design, obs, p, archive):
    f, s = np.array(design["spectrum"]), obs.uncertainty
    spectra, counts = {}, []
    for name, number in (("conditional", 30), ("fixed", 20)):
        report = STUDY/(name+".json")
        proof = read(report)
        raw = ROOT/f"results/rce_p7_{name}_2026_12_15.jsonl"
        require(proof["candidate_data"] and proof["numerical_replay_passed"]
                and proof["observation_sha256"] == obs.sha256
                and np.array_equal(proof["settings"]["sigma"], s)
                and pin(raw)["sha256"] == proof["archive"][str(raw.relative_to(ROOT))], "Changed path")
        for file in (report, raw):
            archive[str(file.relative_to(ROOT))] = pin(file)["sha256"]
        rows = map(json.loads, raw.read_text().splitlines())
        states = [(x, y) for event in rows if event["event"] == "resolved"
                  for x, y in zip(event["points"], event["prediction"], strict=True)]
        require(len(states) == number == proof["independent_states"]
                and [x for x, _ in states] == [v["parameters"] for v in proof["states"]]
                and np.max(abs(p-states[0][0])) < 1.e-14
                and np.max(abs((f-states[0][1])/s)) < 1.e-7, "Different injected spectrum")
        counts.append(len(states)-1)
        for x, y in states[1:]:
            require(np.max(abs(p-x)) > 1.e-14, "Repeated center")
            first = spectra.setdefault(tuple(x), np.asarray(y))
            require(np.max(abs((first-y)/s)) < 1.e-7, "Inconsistent repeated spectrum")
    delta = (np.array(list(spectra.values()))-f)/s
    require(np.isfinite(delta).all() and np.min(np.linalg.norm(delta, axis=1)) > 0., "Invalid alternative")
    return delta, dict(per_path=counts, distinct=len(delta), parameters=list(spectra))


def compare(delta, cov, noise):
    """Compare twice the largest log ratio against its conditional Gaussian law."""
    chol = np.linalg.cholesky(cov)
    basis = np.linalg.solve(chol, delta.T)
    size = np.sum(basis**2, axis=0)

    def best(z):
        return np.maximum(0., np.max(2.*z@basis-size, axis=1))

    whitened = np.linalg.solve(chol, noise.T).T
    observed = best(whitened)
    norm = np.sum(whitened**2, axis=1)
    direct = np.maximum.reduce([norm-np.sum((whitened-v)**2, axis=1) for v in basis.T])
    np.testing.assert_allclose(observed, np.maximum(0., direct), rtol=1.e-10, atol=1.e-10)
    # The same independent normal controls compare every covariance and duration.
    rng = np.random.default_rng(SEED)
    calibration = best(rng.standard_normal((N, len(cov))))
    threshold = np.sort(calibration)[int(np.ceil(.95*(N+1)))-1]
    require(threshold > 0., "Discrete tie at the reference threshold")
    control = best(rng.standard_normal((N, len(cov))))
    return dict(threshold=float(threshold), reference_above=int(np.sum(control > threshold)),
                held_out_above=int(np.sum(observed > threshold)),
                median=float(np.median(observed)), quantile_95=float(np.quantile(observed, .95)),
                max_replay_error=float(np.max(abs(observed-np.maximum(0., direct)))))


def evaluate(path, smoke=False):
    design, visit, fit = held.inputs()
    rows, p, w, modes, _ = fit
    obs, _, _ = visit
    archive = dict(design["archive"])
    for file in (Path(__file__), path):
        archive[str(file.relative_to(ROOT))] = pin(file)["sha256"]
    count = 2 if smoke else DRAWS
    if not smoke:
        evidence = STUDY/"totality.json"
        proof = read(evidence)
        require(proof["draws"] == count and proof["overlap"] == 0 and proof["visits"] == 1
                and all(archive[k] == v for k, v in proof["archive"].items()), "Different holdout")
        archive[str(evidence.relative_to(ROOT))] = pin(evidence)["sha256"]
    delta, grid = alternatives(design, obs, p, archive)
    score = np.linalg.qr(w, mode="reduced")[0]
    tests = []
    with np.load(path, allow_pickle=False) as z:
        require(json.loads(str(z["design"])) == design, "Changed settings")
        for n in LENGTHS:
            data = z[str(n)]
            require(data.shape == (count, 243) and np.isfinite(data).all(), "Missing trials")
            for i, label in enumerate(("fixed", "refitted"), 1):
                noise = (data[:, 1+121*(i-1):1+121*i]-design["spectrum"])/obs.uncertainty
                pools = [rows[side, n][i] for side in SIDES]
                cov = sum(np.cov(x, rowvar=False) for x in pools)/2
                # Factor the empirical covariance after projection into each chosen space.
                recipes = {"diagonal": np.eye(len(w))}
                for key, q in (("two_modes", modes), ("three_scores", score)):
                    vals, vec = np.linalg.eigh(q.T@cov@q)
                    u = q@vec
                    recipes[key] = recipes["diagonal"]+(u*np.maximum(0., vals-1.))@u.T
                    train = np.vstack([x-x.mean(0) for x in pools])/np.sqrt(2*(DRAWS-1))
                    expected = held.prior.local.recipes(train, q)["two_modes"]
                    np.testing.assert_allclose(recipes[key], expected, atol=1.e-12, rtol=1.e-12)
                tests.append(dict(length=n, timing=label,
                    results={k: compare(delta, c, noise) for k, c in recipes.items()}))
    for key, value in archive.items():
        verify(dict(path=str(ROOT/key), sha256=value))
    return dict(schema="exojax.p7-ratio-test/1", archive=archive, design=grid, tests=tests,
                simulations=count, per_control=N, seed=SEED, true_input=p.tolist(),
                scope="Conditional check on two fixed sets of physical alternatives from the same visit.",
                calibration_adopted=False, fitted_chains_changed=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate(args.path.resolve(), args.smoke)
    if args.output:
        require(not args.smoke, "No partial reports")
        with args.output.open("x") as out:
            print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=out)
    print(result["design"]["distinct"], len(result["tests"]))
