"""Integrate the bounded local P7 response at each measured geometry.

Only the depth response is linearized. All three uniform physical priors
have their original limits. These integrals check a local approximation.
They do not take the place of a single equilibrium or sampler response.
"""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr, roots_legendre

import measure_rce_p7_geometry_2026_12_15 as trial
from measure_rce_p7_geometry_2026_12_15 import ROOT, STUDY, pin, read, require, verify


@lru_cache(maxsize=8)
def grid(order):
    return roots_legendre(order)


def bounded(mean, cov, lo, hi, n):
    """Integrate over the first two coordinates and condition on them."""
    u, w = grid(n)
    half = (hi[:2]-lo[:2])*.5
    x = .5*(lo[:2]+hi[:2])+u[:, None]*half
    z = np.stack(np.meshgrid(*x.T, indexing="ij"), axis=-1).reshape(-1, 2)-mean[:2]
    a = cov[:2, :2]
    b = np.linalg.solve(a, cov[:2, 2])
    sd = np.sqrt(cov[2, 2]-cov[2, :2]@b)
    r = z@b
    norm = np.prod(half)/(2.*np.pi*np.sqrt(np.linalg.det(a)))
    weights = norm*np.outer(w, w).ravel()*np.exp(-.5*np.sum(z*(z@np.linalg.inv(a)), axis=1))
    q, h = (lo[2]-mean[2]-r)/sd, (hi[2]-mean[2]-r)/sd
    def phi(v):
        return np.exp(-.5*v*v)/np.sqrt(2.*np.pi)

    keep = np.where(q > 0., ndtr(-q)-ndtr(-h), ndtr(h)-ndtr(q))
    shift = phi(q)-phi(h)
    m = r*keep+sd*shift
    s = (r*r+sd**2)*keep+2.*sd*r*shift+sd**2*(q*phi(q)-h*phi(h))
    mass = weights@keep
    require(np.isfinite(mass) and 0. < mass <= 1.+1.e-10, "Invalid box mass")
    weights /= mass
    delta = np.r_[(weights*keep)@z, weights@m]
    second = np.empty((3, 3))
    second[:2, :2] = (z.T*(weights*keep))@z
    second[:2, 2] = second[2, :2] = (weights*m)@z
    second[2, 2] = weights@s
    result = second-np.outer(delta, delta)
    require(np.linalg.eigvalsh(result)[0] > 0., "Indefinite box covariance")
    return mass, mean+delta, result


def integrate(row, depth, obs, p, f, j, lo, hi):
    rec = trial.stress(obs.recipe, row["signs"])
    check = trial.projection(obs, (p, f, j), rec, depth)
    require(all(row[k] == v for k, v in check.items()), "Different measured response")
    # Rebuild the Gaussian from the precision matrix rather than the pseudoinverse.
    model = f*row["area"]
    w = row["area"]*j/obs.uncertainty[:, None]
    cov = np.linalg.inv(w.T@w)
    mean = p+cov@w.T@((depth-model)/obs.uncertainty)
    mean[-1] += row["log_amplitude_change"]
    np.testing.assert_allclose(mean, row["linear_estimate"], rtol=0., atol=1.e-12)
    m, mu, v = bounded(mean, cov, lo, hi, 96)
    a, b, c = bounded(mean, cov, lo, hi, 64)
    error = max(abs(a-m), np.max(abs(b-mu)), np.max(abs(c-v)))
    excluded = ndtr((lo[1]-mean[1])/np.sqrt(cov[1, 1]))
    # Ignoring the other faces gives separate lower and upper bounds on the mass.
    scale = np.sqrt(np.diag(cov))
    tails = ndtr((lo-mean)/scale)+ndtr((mean-hi)/scale)
    require(1.-tails.sum()-1.e-11 < m < 1.-max(tails)+1.e-11 and error < 1.e-10,
            "Quadrature did not agree with the marginal bounds")
    # Only the lower C/O bound may be active in this specific diagnostic.
    mode = mean+cov[:, 1]*(max(mean[1], lo[1])-mean[1])/cov[1, 1]
    mode[1] = max(mean[1], lo[1])
    gradient = w.T@w@(mode-mean)
    require(np.all((lo <= mode) & (mode <= hi)) and np.max(abs(gradient[[0, 2]])) < 1.e-9
            and gradient[1] >= -1.e-10, "Other faces needed")
    return dict(**row, probability_below_lower_CO=excluded, box_mass=m, box_mean=mu.tolist(),
                box_mode=mode.tolist(), unconstrained_covariance=cov.tolist(),
                box_covariance=v.tolist(), box_sd=np.sqrt(np.diag(v)).tolist(), refinement_error=error)


def analyze(path):
    data = read(path)
    obs, fit, d = trial.inputs()
    p, f, j, archive = trial.center(obs)
    key = data["spectra"]
    require(data["external"] == obs.sha256 and data["parameters"] == p.tolist()
            and data["table"] == trial.TABLE and data["axes"] == list(trial.TESS)
            and data["scales"] == json.loads(json.dumps(trial.TESS))
            and data["archive"] == {**archive, key:pin(ROOT/key)["sha256"]}, "Changed geometry experiment")
    for file in [ROOT/key, path, Path(__file__), STUDY/"corrected.json"]:
        archive[str(file.resolve().relative_to(ROOT))] = pin(file)["sha256"]
    limits = read(STUDY/"corrected.json")
    lo, hi = map(np.asarray, (limits["prior_lower"], limits["prior_upper"]))
    expected = [(), *trial.product((-1, 0, 1), repeat=3)]
    require([tuple(e["signs"]) for e in data["rows"]] == expected, "Wrong geometry table")
    replay = 0.
    tests = []
    with np.load(ROOT/key) as z:
        for case, time, depth in zip(data["rows"], z["centers"], z["depth"], strict=True):
            require(case["center"] == time, "Different timing")
            rec = trial.stress(obs.recipe, case["signs"])
            white = [d[k] for k in ("time_bmjd_tdb", "integration", "white_observed", "white_error", "keep")]
            require(time == fit.fit_center(*white, rec), "Timing replay failed")
            matrix, _, _ = fit.design_matrix(d["time_bmjd_tdb"], d["integration"], time, rec)
            # Independent QR solution for all 121 light curves at the stored time.
            for i, r in enumerate(obs.row_indices):
                use = d["mask"][r]
                err = d["error"][r, use]
                q, u = np.linalg.qr(matrix[use]/err[:, None])
                b = np.linalg.solve(u, q.T@(d["observed"][r, use]/err))
                replay = max(replay, abs(depth[i]-b[2]/b[0])/obs.uncertainty[i])
            tests.append(integrate(case, depth, obs, p, f, j, lo, hi))
    require(replay < 1.e-6 and tests[0]["max_bin_sigma"] < 1.e-6, "Depth replay changed")
    return dict(schema="exojax.p7-geometry-local/1", archive=archive, observations=obs.sha256,
                source=pin(path), table=trial.TABLE, axes=list(trial.TESS), scales=trial.TESS, rows=tests,
                prior_lower=lo.tolist(), prior_upper=hi.tolist(), maximum_replay_sigma=replay,
                physical_likelihood_changed=False, joint_prior_assumed=False, calibrated=False,
                scope="The 121 measured depths in each geometry and the linear spectral response around the fixed P7 initialization. All original uniform bounds.",
                limitations="The TESS marginal scales specify stress tests. No joint distribution, nonlinear atmospheric recovery or posterior claim.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.path)
    if args.output:
        with args.output.open("x") as out:
            print(json.dumps(result, indent=2, allow_nan=False), file=out)
    print(result["maximum_replay_sigma"], max(v["refinement_error"] for v in result["rows"]))
