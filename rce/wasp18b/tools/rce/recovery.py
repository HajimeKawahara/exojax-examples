"""Request exact spectra for the six predefined WASP-18b recovery fits."""

import numpy as np
from scipy.optimize import least_squares


class Pending(Exception):
    """The provider still needs to compute this particular parameter point."""


def design(truth, lower, upper):
    return truth + .02*(upper-lower)*np.array([[-.6, .5, -.4], [.5, -.6, .4], [.4, .5, -.5]])


def fits(truth, lower, upper, injected, sigma, evaluate, uncertainty):
    """Run each fit up to its next request, using previously measured values verbatim.

    Replay is deterministic. A missing point suspends the fit and a failure
    invalidates it. The likelihood never receives a surrogate or a penalty.
    """
    truth, lower, upper, injected, sigma = map(np.asarray, (truth, lower, upper, injected, sigma))
    starts = design(truth, lower, upper)
    if (truth.shape != (3,) or not np.all((lower < starts) & (starts < upper))
            or sigma.shape != injected.shape or sigma.ndim != 1 or not np.all(sigma > 0)
            or not np.all(np.isfinite(sigma) & np.isfinite(injected))):
        raise ValueError("Invalid recovery design")
    noise = np.random.default_rng(20261014).normal(size=sigma.size)*sigma
    requests, results = {}, []
    for label, observed in (("none", injected), ("observed", injected+noise)):
        runs = []
        for start in starts:
            row = dict(initial=start.tolist(), points=[])
            runs.append(row)

            def prediction(p):
                if not row["points"] or row["points"][-1] != p.tolist():
                    row["points"].append(p.tolist())
                try:
                    f, j = evaluate(p)
                except Pending:
                    requests[tuple(p)] = p.copy()
                    raise
                f, j = map(np.asarray, (f, j))
                if (f.shape != sigma.shape or j.shape != (f.size, 3)
                        or not np.isfinite(f).all() or not np.isfinite(j).all()):
                    raise ValueError("Invalid response")
                return f, j

            try:
                fit = least_squares(lambda p: (prediction(p)[0]-observed)/sigma,
                        start, jac=lambda p: prediction(p)[1]/sigma[:, None],
                        bounds=(lower, upper), x_scale=upper-lower,
                        ftol=1.e-8, xtol=1.e-8, gtol=1.e-8, max_nfev=20)
            except Pending:
                row.update(status="pending")
                continue
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                row.update(status="failed", error=str(error))
                continue
            check = uncertainty(fit.jac, fit.x, truth, lower, upper)
            offset = np.max(abs((fit.x-truth)/(upper-lower)))
            recovered = offset < 1.e-4 if label == "none" else check["truth_within_3sigma"]
            row.update(status="complete", parameters=fit.x.tolist(), code=int(fit.status),
                       evaluations=fit.nfev, chi_square=float(fit.fun@fit.fun), uncertainty=check,
                       offset=float(offset), passed=bool(fit.success and recovered))
        spread = None
        if all("parameters" in r for r in runs):
            spread = float(np.max(np.ptp([r["parameters"] for r in runs], axis=0)/(upper-lower)))
        results.append(dict(noise=label, runs=runs, spread=spread, observed=observed.tolist(),
                            passed=all(r.get("passed") for r in runs) and spread < 1.e-3))
    return list(requests.values()), results
