"""Bounded prior prediction, spectral derivatives, or synthetic recovery.

Use the accepted P7 physics, 121 candidate fp/fs bins, R=700 response, and
provided diagonal errors. The unchanged study box is uniform in log10 metal,
C/O, and log irradiation. Failed numerical evaluations remain explicit.
No HMC, posterior sampling, covariance correction, or prior trimming occurs.
"""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from _rce_wasp18b_p8_check import execute, prepared
from _rce_wasp18b_p8_model import BANK_INPUTS, PreparedPreflightModel, accepted_coefficient_reader
from diagnose_rce_wasp18b_p8_initialization import ROOT, require


class BudgetExceeded(RuntimeError):
    pass


def run(args, report, checkpoint):
    started = perf_counter()

    def save():
        checkpoint()
        if args.max_seconds and perf_counter() - started >= args.max_seconds:
            raise BudgetExceeded("Preflight wall-time budget reached")

    try:
        with prepared(report) as (column, context, original):
            model = PreparedPreflightModel(column, context, original)
            report.update(status="running", mode=args.mode, random_seed=args.seed,
                maximum_seconds=args.max_seconds, prior_lower=model.lower.tolist(),
                prior_upper=model.upper.tolist(),
                prior_measure="Independent uniform in log10 metallicity, C/O, and log irradiation",
                observation_assumptions="Candidate fp/fs; fixed geometry/timing; supplied diagonal errors; R=700",
                seed_bank=[dict(case=row["case"], state=row["state"]) for row in model.bank],
                solve_compile_seconds=model.solver.compile_seconds, evaluations=[])
            sigma = np.asarray(column.observation.uncertainty)
            truth = np.asarray(original["configuration"]["parameters"])
            cache = {}

            def predict(parameters, derivatives=False):
                key = (tuple(parameters), derivatives)
                if key == cache.get("key"):
                    return cache["value"]
                save()
                record = dict(parameters=np.asarray(parameters).tolist(), derivatives=derivatives)
                report["evaluations"].append(record)
                try:
                    value = model.predict(parameters, record, save, derivatives=derivatives)
                    record["status"] = "valid"
                    cache.update(key=key, value=value)
                    return value
                except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                    record.update(status="failed", error=f"{type(error).__name__}: {error}")
                    raise
                finally:
                    checkpoint()

            with accepted_coefficient_reader(column, report):
                if args.mode == "prior":
                    rng = np.random.default_rng(args.seed)
                    points = rng.uniform(model.lower, model.upper, size=(args.count, 3))
                    report["draws"] = points.tolist()
                    save()
                    for index, p in enumerate(points):
                        row = dict(draw=index, parameters=p.tolist(), passed=False)
                        report["runs"].append(row)
                        try:
                            prediction, _ = predict(p)
                            row.update(passed=True, prediction=prediction.tolist())
                        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                            row["error"] = f"{type(error).__name__}: {error}"
                        save()
                    report["passed"] = all(row["passed"] for row in report["runs"])
                    if report["passed"]:
                        spectra = np.asarray([row["prediction"] for row in report["runs"]])
                        report["prediction_quantiles"] = np.quantile(spectra, [.05, .5, .95], axis=0).tolist()
                        # Repeat the first primal after every other point. Bypass
                        # prediction caching and compare every returned state field.
                        repeated = dict(role="call_order_control")
                        report["repeat"] = repeated
                        model.solve(points[0], repeated, save)
                        first = report["evaluations"][0]["state"]
                        physical = ("temperature", "bottom_temperature", "convective_mask", "radiative_flux")
                        report["call_order_independent"] = all(np.array_equal(
                            repeated["state"][field], first[field]) for field in physical)
                        report["passed"] &= report["call_order_independent"]
                elif args.mode == "spectrum":
                    prediction, jacobian = predict(truth, True)
                    report["truth_prediction"] = prediction.tolist()
                    direction = np.array([.4, -.3, .2])
                    expected = jacobian @ direction
                    for h in (1e-4, 5e-5):
                        minus, _ = predict(truth - h*direction)
                        plus, _ = predict(truth + h*direction)
                        difference = (plus-minus)/(2*h)
                        error = float(np.linalg.norm((difference-expected)/sigma)
                                      / max(1., np.linalg.norm(expected/sigma)))
                        report["runs"].append(dict(step=h, direction=direction.tolist(),
                            finite_difference=difference.tolist(), relative_weighted_error=error,
                            passed=bool(np.isfinite(error) and error <= .005)))
                        save()
                    report["passed"] = all(row["passed"] for row in report["runs"])
                else:
                    from scipy.optimize import least_squares
                    from rce_synthetic_retrieval import _uncertainty

                    injected, _ = predict(truth, True)
                    noise = (np.zeros_like(sigma) if args.noise == "none" else
                             np.random.default_rng(args.seed).normal(size=sigma.size)*sigma)
                    observed = injected + noise
                    starts = truth + .02*(model.upper-model.lower)*np.array(
                        [[-.6, .5, -.4], [.5, -.6, .4], [.4, .5, -.5]])
                    report.update(truth=truth.tolist(), noise=args.noise,
                                  synthetic_data=observed.tolist(), uncertainty=sigma.tolist(),
                                  initial_parameters=starts.tolist())
                    for initial in starts:
                        row = dict(initial=initial.tolist(), passed=False)
                        report["runs"].append(row)
                        try:
                            fitted = least_squares(
                                lambda p: (predict(p, True)[0]-observed)/sigma,
                                initial, jac=lambda p: predict(p, True)[1]/sigma[:, None],
                                bounds=(model.lower, model.upper), x_scale=model.upper-model.lower,
                                ftol=1e-8, xtol=1e-8, gtol=1e-8, max_nfev=args.max_evaluations)
                            uncertainty = _uncertainty(fitted.jac, fitted.x, truth, model.lower, model.upper)
                            recovered = (np.max(np.abs((fitted.x-truth)/(model.upper-model.lower))) < 1e-4
                                         if args.noise == "none" else uncertainty["truth_within_3sigma"])
                            row.update(parameters=fitted.x.tolist(), status=int(fitted.status),
                                message=fitted.message, evaluations=fitted.nfev,
                                chi_square=float(np.dot(fitted.fun, fitted.fun)), uncertainty=uncertainty,
                                passed=bool(fitted.success and recovered))
                        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                            row["error"] = f"{type(error).__name__}: {error}"
                        save()
                    report["passed"] = len(report["runs"]) == 3 and all(row["passed"] for row in report["runs"])
                    if all("parameters" in row for row in report["runs"]):
                        fitted = np.asarray([row["parameters"] for row in report["runs"]])
                        agreement = float(np.max(np.ptp(fitted, axis=0)/(model.upper-model.lower)))
                        report["multistart_spread_over_prior_width"] = agreement
                        report["passed"] &= agreement < 1e-3
            report.update(status="complete", hmc_ready=False,
                hmc_readiness_note="This individual check does not certify all pre-HMC gates.")
    except BudgetExceeded as error:
        report.update(status="time_budget", passed=False, error=str(error), hmc_ready=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=("prior", "spectrum", "recovery"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261014)
    parser.add_argument("--noise", choices=("none", "observed"), default="observed")
    parser.add_argument("--max-evaluations", type=int, default=20)
    parser.add_argument("--max-seconds", type=float, default=1500,
                        help="Wall-time budget; zero permits an explicitly scheduled longer run")
    args = parser.parse_args()
    require(args.count > 0 and args.max_evaluations > 0 and args.max_seconds >= 0, "Invalid budgets")
    execute(args, "exojax.p8-preflight/1", run, [__file__,
        ROOT / "continuation/_rce_wasp18b_p8_model.py", *BANK_INPUTS,
        ROOT / "examples/_rce_wasp18b_sensitivity.py"])
