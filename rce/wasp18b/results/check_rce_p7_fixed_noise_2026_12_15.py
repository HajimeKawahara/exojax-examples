"""Use a single offset and normalization covariance across all block lengths.

Use refitted white timing in training and testing. The two tests on the
baselines train on the opposite side. The total eclipse test trains on
both baselines. Only the latter covariance is used for numerical controls.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

import analyze_rce_p8_source_fits_2026_12_15 as fitted
import check_rce_p7_likelihood_ratios_2026_12_15 as ratios
import correlated
import likelihood
from check_rce_p7_likelihood_ratios_2026_12_15 import (
    ROOT, STUDY, DRAWS, LENGTHS, SIDES, held, pin, read, require, verify,
)


TOTALITY = ROOT/"results/rce_p7_totality_2026_12_15.npz"


def train(rows, pools, modes):
    """Give every training pool and every duration equal weight after centering."""
    arrays = [rows[s, n][2] for s in pools for n in LENGTHS]
    packed = np.vstack([a-a.mean(0) for a in arrays])/np.sqrt(len(arrays)*(DRAWS-1))
    covariance = held.prior.local.recipes(packed, modes)["two_modes"]
    small = sum(np.cov(a@modes, rowvar=False) for a in arrays)/len(arrays)
    values, vectors = np.linalg.eigh(small)
    basis = modes@vectors
    excess = np.maximum(values-1., 0.)
    np.testing.assert_allclose(covariance, np.eye(len(modes))+(basis*excess)@basis.T, atol=1.e-12, rtol=1.e-12)
    return covariance, dict(directions=basis.tolist(), excess=excess.tolist(), pools=pools)


def covariance(model):
    basis, excess = np.array(model["directions"]), np.asarray(model["excess"])
    require(basis.shape == (121, 2) and excess.shape == (2,) and np.all(excess >= 0.), "Invalid modes")
    np.testing.assert_allclose(basis.T@basis, np.eye(2), atol=1.e-12)
    return np.eye(len(basis))+(basis*excess)@basis.T


def controls(c, obs, p, w, bounds, archive):
    """Compare the complete normalized density and derivative in two coordinates."""
    s = obs.uncertainty
    transform, errors = correlated.decorrelate(s, c)
    sigma = c*s[:, None]*s
    np.testing.assert_allclose(transform@sigma@transform.T, np.diag(errors**2), atol=1.e-19, rtol=1.e-12)
    np.testing.assert_allclose(np.linalg.det(transform), 1., atol=1.e-12, rtol=0.)
    sign, logdet = np.linalg.slogdet(sigma)
    require(sign == 1 and jax.config.x64_enabled, "Need a positive definite covariance and double precision")
    log_norm = logdet+len(s)*np.log(2*np.pi)
    values, gradients, norms = [], [], []
    center = None
    for name in ("conditional", "fixed"):
        path = STUDY/f"requests_{name}.json"
        archive[str(path.relative_to(ROOT))] = pin(path)["sha256"]
        record = read(path)
        require(record["replay"]["exact_events"] and np.array_equal(s, record["settings"]["sigma"]),
                "Different recorded path")
        for index, entry in enumerate(record["responses"]):
            r, j = np.asarray(entry["residual"]), np.asarray(entry["jacobian"])
            residual, jac = transform@r, transform@j
            def affine(delta):
                return likelihood.log_likelihood(residual+jac@delta, jnp.zeros(len(s)), errors)
            value, grad = jax.value_and_grad(affine)(jnp.zeros(3))
            scaled = np.linalg.solve(sigma, r)
            values.append(float(abs(value+.5*(r@scaled+log_norm))))
            gradients.append(float(np.max(abs(np.asarray(grad)+j.T@scaled)/(1.+abs(j.T@scaled)))))
            norms.append(float(abs(r@scaled-np.sum((residual/errors)**2))))
            if index == 0:
                np.testing.assert_allclose(w, j/s[:, None], atol=1.e-7, rtol=1.e-7)
                if center is not None:
                    np.testing.assert_allclose(center, r/s, atol=1.e-7, rtol=0.)
                center = r/s
    require(len(values) == 50 and max(values+gradients+norms) < 1.e-8, "Changed likelihood or score")
    tangent = []
    for a, e in ((np.eye(len(s)), s), (transform, errors)):
        ref = SimpleNamespace(p=p, sigma=e, observed=np.zeros(len(s)))
        tangent.append(fitted.fit(ref, a@(center*s), a@(w*s[:, None]), *bounds))
    return dict(positions=len(values), log_density=max(values), score=max(gradients), quadratic=max(norms),
                diagonal_fit=tangent[0], correlated_fit=tangent[1])


def evaluate():
    design, visit, fit = held.inputs()
    obs = visit[0]
    rows, p, w, modes, bounds = fit
    record = read(STUDY/"totality.json")
    archive = dict(record["archive"])
    require(record["draws"] == DRAWS and not record["overlap"] and all(
            archive[k] == v for k, v in design["archive"].items()), "Changed injections")
    for file in (STUDY/"totality.json", STUDY/"likelihood_ratios.json", __file__, ratios.__file__,
                 correlated.__file__, likelihood.__file__, fitted.__file__, fitted.box.__file__):
        path = Path(file).resolve()
        archive[str(path.relative_to(ROOT))] = pin(path)["sha256"]
    delta, grid = ratios.alternatives(design, obs, p, archive)
    require(grid["distinct"] == 46 and json.loads(json.dumps(grid)) == read(
            STUDY/"likelihood_ratios.json")["design"], "Different alternatives")
    output = {}
    with np.load(TOTALITY, allow_pickle=False) as z:
        require(json.loads(str(z["design"])) == design, "Unmatched eclipse test")
        for test in (*SIDES, "totality"):
            pools = [s for s in SIDES if s != test]
            c, model = train(rows, pools, modes)
            np.testing.assert_allclose(c, covariance(model), atol=1.e-12, rtol=1.e-12)
            trials = []
            for n in LENGTHS:
                if test == "totality":
                    noise = (z[str(n)][:, 122:]-design["spectrum"])/obs.uncertainty
                else:
                    noise = rows[test, n][2]
                require(noise.shape == (DRAWS, 121), "Incomplete residual test")
                check = held.prior.diagnostic(w, c, noise, p, bounds)
                trial = ratios.compare(delta, c, noise)
                trials.append(dict(length=n, intervals=check, ratios=trial))
            require(len({x["ratios"]["threshold"] for x in trials}) == 1, "Changed threshold within a pool")
            output[test] = dict(training=model, trials=trials)
    numerical = controls(covariance(output["totality"]["training"]), obs, p, w, bounds, archive)
    for key, digest in archive.items():
        verify(dict(path=str(ROOT/key), sha256=digest))
    return dict(schema="exojax.fixed-errors/1", archive=archive, tests=output, numerical=numerical,
                sigma=obs.uncertainty.tolist(), observation=obs.sha256, draws=DRAWS, per_control=ratios.N,
                scope="Fixed covariance stress test with fitted times. One visit with shared masks and templates.",
                calibration_adopted=False, independent_observations=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = evaluate()
    if args.output:
        with args.output.open("x") as out:
            print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False), file=out)
    print(report["numerical"])
