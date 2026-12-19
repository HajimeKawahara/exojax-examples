"""Test the joint likelihood score and two physical contrasts at the injected P8 truth."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import chi2

import check_rce_p8_candidate_noise_2026_12_15 as paired
from check_rce_p8_candidate_noise_2026_12_15 import DRAWS, LENGTHS, ROOT, STUDY, pin, read, require, verify
from recovery import design as starts
import retry_rce_p8_local_recovery_2026_12_16 as audited


def statistics(r, j, delta, covariance):
    """Check the score with a QR factorization and direct inverse-covariance products."""
    require(r.ndim == 2 and r.shape[1] == 121 and j.shape == (121, 3) and delta.shape == (121, 2)
            and covariance.shape == (121, 121) and np.linalg.matrix_rank(j) == 3
            and np.allclose(covariance, covariance.T, atol=1.e-13, rtol=0.), "Invalid score comparison")
    factor = np.linalg.cholesky(covariance)
    noise = np.linalg.solve(factor, r.T).T
    q, _ = np.linalg.qr(np.linalg.solve(factor, j))
    projection = noise@q
    statistic = np.sum(projection**2, axis=1)
    precision_j = np.linalg.solve(covariance, j)
    score = r@precision_j
    information = j.T@precision_j
    direct = np.sum(score*np.linalg.solve(information, score.T).T, axis=1)
    error = float(np.max(abs(statistic-direct)))
    require(error < 1.e-8, "Inconsistent joint score")
    scaled = score/np.sqrt(np.diag(information))

    contrasts = []
    for d in delta.T:
        v = np.linalg.solve(factor, d)
        size = np.linalg.norm(v)
        require(size > 0, "Empty physical displacement")
        z = noise@v/size
        twice_gain = np.sum(noise**2, axis=1)-np.sum((noise-v)**2, axis=1)
        residual = np.max(abs(twice_gain-(2*r-d)@np.linalg.solve(covariance, d)))
        require(residual < 1.e-8, "Inconsistent finite likelihood ratio")
        contrasts.append(dict(distance=float(size), spread=float(np.std(z, ddof=1)),
                              wins=int(np.sum(twice_gain > 0.)), error=float(residual)))
    return dict(draws=len(r), exceed=int(np.sum(statistic > chi2.ppf(.95, 3))),
                mean=float(np.mean(statistic)), error=error, contrasts=contrasts,
                score_sd=scaled.std(axis=0, ddof=1).tolist(), score_mean=scaled.mean(axis=0).tolist(),
                covariance_eigenvalues=np.linalg.eigvalsh(np.cov(projection.T)).tolist())


def review():
    plan, _, (p, bounds, sigma, _, j, fixed, _) = paired.inputs()
    archive = {}

    def include(name):
        data = read(ROOT/name)
        for key, value in {**data["archive"], str(name): pin(ROOT/name)["sha256"]}.items():
            require(archive.setdefault(key, value) == value, "Conflicting source")
        return data

    reference = include((STUDY/"candidate_noise.json").relative_to(ROOT))
    require(reference["injection"] == plan["spectrum"] and reference["truth"] == p.tolist()
            and not reference["overlap"] and reference["draws"] == DRAWS, "Unpaired eclipse")
    for name in (__file__, audited.__file__):
        archive[str(Path(name).resolve().relative_to(ROOT))] = pin(name)["sha256"]
    offsets = starts(p, *bounds)[:2]
    changes = []
    for number, position in zip((0, 3), offsets, strict=True):
        base = f"results/rce_p8_recovery_2026_12_15_122_{number}"
        include(base+"_verified.json")
        proof = audited.saved(base.removeprefix("results/rce_p8_"))
        request = read(ROOT/(base+"_p7_request.json"))
        trial = request["trajectory"]
        require(proof["layers"] == 122 and proof["root_checks"]["passed"] and proof["derivative_verified"]
                and trial["noise"] == "none" and trial["history"] == [] and proof["model"] == request["model"]
                and np.array_equal(proof["parameters"], position) and base+"_p7_request.json" in archive
                and base+"_p7.npz" in archive, "Unverified physical contrast")
        with np.load(ROOT/(base+"_p7.npz")) as data:
            require(np.array_equal(data["parameters"][0], position) and np.array_equal(data["sigma"], sigma),
                    "Different measurement")
            changes.append((data["prediction"][0]-plan["spectrum"])/sigma)
    delta = np.stack(changes, axis=1)
    for key, value in archive.items():
        verify(dict(path=ROOT/key, sha256=value))
    seed = 20270121
    gaussian = np.random.default_rng(seed).normal(size=(32768, len(sigma)))
    recipes = {"diagonal": np.eye(len(sigma)), "common": fixed}
    controls = {k: statistics(gaussian@np.linalg.cholesky(c).T, j, delta, c) for k, c in recipes.items()}
    samples = []
    key = "results/rce_p8_candidate_noise_2026_12_15.npz"
    require(key in archive, "Missing injected data")
    with np.load(ROOT/key) as data:
        require(json.loads(str(data["design"])) == plan, "Different eclipse timing or masks")
        for length in LENGTHS:
            r = (data[str(length)][:, 122:]-plan["spectrum"])/sigma
            require(r.shape == (DRAWS, 121), "Incomplete timing refits")
            samples.append(dict(length=length, **{k: statistics(r, j, delta, c) for k, c in recipes.items()}))
    return dict(schema="exojax.score-noise/1", archive=archive, truth=p.tolist(), offsets=offsets.tolist(),
                controls=controls, results=samples, threshold=float(chi2.ppf(.95, 3)), seed=seed,
                visits=1, calibration_adopted=False, scope="Likelihood scores at the injection and two fixed alternatives.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = review()
    if args.output:
        with args.output.open("x") as stream:
            print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False), file=stream)
    print([(v["length"], v["diagonal"]["exceed"], v["common"]["exceed"]) for v in report["results"]])
