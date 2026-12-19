"""Distinguish physical solutions on the same grid without selecting branch probabilities.

Compare normalized densities with the measured depths. Separately, inject
each spectrum and compare it to the other at the fixed physical inputs.
Residual transfer from the warm injections is a sensitivity experiment.
"""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import expit, ndtr

import analyze_rce_p8_front_response_2026_12_15 as front
import check_rce_p7_fixed_noise_2026_12_15 as noise
import correlated
import likelihood
import marginal
from check_rce_p7_fixed_noise_2026_12_15 import (
    ROOT, STUDY, LENGTHS, DRAWS, TOTALITY, pin, read, require, verify,
)


def compare(f, j, y, s, c, trials):
    """The test statistic is the log likelihood of the second minus the first."""
    sigma = c*s[:, None]*s
    t, d = correlated.decorrelate(s, c)
    r = y-f
    u = np.linalg.solve(sigma, r.T).T
    chi = np.sum(r*u, axis=1)
    ll = -.5*(chi+np.linalg.slogdet(sigma)[1]+len(s)*np.log(2*np.pi))
    score = np.einsum("bij,bi->bj", j, u)
    gap = f[1]-f[0]
    direction = np.linalg.solve(sigma, gap)
    distance = float(np.sqrt(gap@direction))
    gain = float(ll[1]-ll[0])
    np.testing.assert_allclose(gain, (y-f.mean(0))@direction, atol=1.e-9, rtol=1.e-11)

    def mixture(v):
        z = ((f-y)+j@v[:3])@t.T
        a, b = likelihood.log_likelihood(z, jnp.zeros_like(d), d)
        ok = marginal.RceLogProbDiagnostics(0, 0, 0)
        return marginal.marginalize((a, ok), (b, ok), v[3])[0]

    # Probe equal starting odds, equal final contributions and maximum sensitivity.
    checks = []
    for eta in (0., -gain, -.5*gain):
        v, g = jax.value_and_grad(mixture)(jnp.array([0., 0., 0., eta]))
        logp = np.logaddexp(ll[0], ll[1]+eta)-np.logaddexp(0., eta)
        b = expit(eta+gain)
        partial = np.r_[(1-b)*score[0]+b*score[1], b-expit(eta)]
        checks.append([float(abs(v-logp)), float(np.max(abs(g-partial)/(1.+abs(partial))))])
        if eta == -.5*gain:
            np.testing.assert_allclose(g[3], np.tanh(gain/4.), rtol=1.e-10, atol=1.e-10)

    rates = []
    for n, eps in trials.items():
        require(eps.shape == (DRAWS, 121) and np.isfinite(eps).all(), "Changed test")
        # A noise realization is reused once on each possible signal.
        contrast = eps@direction
        differences = contrast[:, None]+np.array([-1., 1.])*distance**2/2.
        for i in (0, 1):
            residuals = f[i]+eps[:, None, :]-f
            chi2 = np.sum(((residuals@t.T)/d)**2, axis=-1)
            np.testing.assert_allclose(.5*(chi2[:, 0]-chi2[:, 1]), differences[:, i], atol=1.e-9, rtol=1.e-10)
        rates.append(dict(length=n, first_wrong=int(np.sum(differences[:, 0] > 0.)),
                          second_wrong=int(np.sum(differences[:, 1] < 0.)), ties=int(np.sum(differences == 0.))))
    require(distance > 0. and np.max(checks) < 1.e-8, "No contrast or inaccurate gradient")
    return dict(chi_square=chi.tolist(), score=score.tolist(), log_ratio=gain,
                maximum_log_odds_derivative=float(np.tanh(abs(gain)/4.)),
                distance=distance, gaussian_error=float(ndtr(-distance/2)), trials=rates,
                maximum_errors=np.max(checks, axis=0).tolist())


def study(n):
    control = STUDY/"fixed_noise.json"
    require(pin(control)["sha256"] == "d06f3184233956990386c38cbdbb26ad9b453099baff2e4b55a6f631af934d13", "Changed covariance")
    recipe = read(control)
    c = noise.covariance(recipe["tests"]["totality"]["training"])
    if n == 482:
        record = STUDY/"front_response.json"
        checked = front.review()
        keys = [front.PREFIX+"_f170.npz", str(front.trial.BASE.relative_to(ROOT))]
        names = ["front170", "b"]
        require(checked["derivative_verified"] and checked["front"] == 170, "Missing front")
    else:
        record = STUDY/"response.json"
        checked = front.response.review([354, 418])
        keys = [f"results/rce_p8_common_{n}_2026_12_15_shared_{b}.npz" for b in "ab"]
        names = ["a", "b"]
        require(n in checked["shared_grids"] and checked["all_local_checks"], "Missing shared grid")
    require(json.loads(json.dumps(checked, allow_nan=False)) == read(record)
            and jax.config.x64_enabled, "Changed audit or precision")
    archive = dict(checked["archive"])
    for key, digest in recipe["archive"].items():
        require(archive.setdefault(key, digest) == digest, "Conflicting measurements")
    for path in (record, control, __file__, front.__file__, noise.__file__, correlated.__file__,
                 likelihood.__file__, marginal.__file__):
        key, digest = str(Path(path).resolve().relative_to(ROOT)), pin(path)["sha256"]
        require(archive.setdefault(key, digest) == digest, "Changed program")
    spectra, gradients = [], []
    for key in keys:
        require(archive[key] == pin(ROOT/key)["sha256"], "Unverified spectrum")
        with np.load(ROOT/key, allow_pickle=False) as z:
            identity = [z[k] for k in ("observed", "sigma")]+[z["parameters"][0]]
            if spectra:
                require(all(np.array_equal(a, b) for a, b in zip((y, s, p), identity)), "Different observation or point")
            y, s, p = identity
            require(z["temperature_K"].shape[1] == n+1, "Different grid")
            spectra.append(z["prediction"][0])
            gradients.append(z["spectral_jacobian"])
    with np.load(TOTALITY, allow_pickle=False) as z:
        design = json.loads(str(z["design"]))
        require(recipe["sigma"] == s.tolist() and archive[str(TOTALITY.relative_to(ROOT))] == pin(TOTALITY)["sha256"],
                "Different errors or trials")
        trials = {k: z[str(k)][:, 122:]-design["spectrum"] for k in LENGTHS}
    cases = {name: compare(np.stack(spectra), np.stack(gradients), y, s, cov, trials)
             for name, cov in (("diagonal", np.eye(len(s))), ("fixed", c))}
    for key, digest in archive.items():
        verify(dict(path=str(ROOT/key), sha256=digest))
    return dict(schema="exojax.p8-distinction/1", layers=n, solution_order=names, parameters=p.tolist(),
                cases=cases, draws_per_duration=DRAWS, archive=archive, branch_prior_assigned=False,
                scope="Two solutions at one cold point. A translated warm residual is a stress test.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layers", type=int, choices=(354, 418, 482))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = study(args.layers)
    if args.output:
        with args.output.open("x") as out:
            print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False), file=out)
    print(report["cases"])
