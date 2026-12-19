"""Run the two original synthetic injections on the accepted 32-layer P7 atmosphere.

The fixed nominal root supplies the starting linearization for every solve.
A CPU band calculation is followed by an independent native zero-update
certificate. Every spectrum uses the complete verified P7 Diffgrid stream.
"""

import argparse
import json
from pathlib import Path
from time import monotonic

import jax
import jax.numpy as jnp
import numpy as np
import scipy

import _rce_p7_cpu_2026_12_15 as setup
import _rce_p7_response_2026_12_15 as blocks
import _rce_wasp18b_p8_branch_spectra as spectra
import _rce_wasp18b_p8_host_native as host
import _rce_wasp18b_p8_model as model
import branch
import rce_synthetic_retrieval as synthetic
import recovery
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify
from rce_wasp18b_validation import serializable

SENSITIVITY = ROOT / "results/rce_wasp18b_p8_temperature_derivatives.json"
PROTOCOL = ROOT / "results/check_rce_wasp18b_p8_preflight.py"
FILES = [__file__, setup.__file__, blocks.__file__, spectra.__file__, host.__file__, model.__file__,
         branch.__file__, recovery.__file__, synthetic.__file__,
         setup.ACCEPTANCE, setup.SAVED, setup.NOMINAL, setup.PLAN, SENSITIVITY, PROTOCOL,
         ROOT / "results/diagnose_rce_wasp18b_p8_visible_equilibrium_merged.py",
         ROOT / "results/diagnose_rce_wasp18b_p8_initialization.py",
         ROOT / "results/diagnose_rce_wasp18b_p8_fallback.py", ROOT / "results/rce_wasp18b_explicit_ckd.py"]


def response(q, matrix, mask, t):
    n = len(t)
    rows = np.r_[0, np.where(mask, np.arange(n, 2*n-1), np.arange(1, n))]
    scale = np.r_[.1, np.where(mask, 1.e-8, .1)]
    a = matrix[rows]/scale[:, None]
    dlog = np.linalg.solve(a[:, :n], -a[:, n:])
    defect = a[:, :n]@dlog + a[:, n:]
    residual = np.max(abs(defect), axis=0)/(1.e-10+1.e-8*np.max(abs(a[:, n:]), axis=0))
    margin = np.min(np.where(mask, -q[1:n]/.1, -q[n:]/1.e-8))
    require(np.max(abs(q[rows]/scale)) <= 1. and margin > 1. and max(residual) <= 1.
            and np.isfinite(dlog).all(), "Invalid smooth response")
    return t[:, None]*dlog, a, float(margin), residual.tolist()


def solve(seed, p, forward, certify, internal, checkpoint):
    x0, p0, q0, j0, mask = seed
    n = len(x0)
    matrix = j0[:, :n]
    dx, mask = branch.active_step(q0+j0[:, n:]@(p-p0), matrix, mask)
    x = x0 if np.array_equal(p0, p) else x0+dx
    path = []
    for i in range(20):
        t = np.exp(x)
        recalculate = bool(i and i % 6 == 0)
        q, j = forward(x, p, derivative=recalculate)
        if recalculate:
            matrix = j[:, :n]
        dx, mask = branch.active_step(q, matrix, mask)
        error = np.max(abs(t*dx))
        flux = np.max(abs(q[:n][np.r_[True, ~mask]]))
        stability = np.max(np.where(mask, abs(q[n:]), q[n:]), initial=0.)
        path.append(dict(x=x, q=q, mask=mask, derivative=recalculate, error_K=error))
        checkpoint(f"iterate {i} {error:.4g} K {flux:.4g} cgs")
        if flux <= .001 and stability <= 1.e-9 and error <= 2.e-8:
            break
        x = x+dx
    else:
        raise ValueError("Correction failed")
    native = jax.block_until_ready(certify(jnp.array(p), (t[:-1], t[-1], mask)))
    state = serializable(native._asdict())
    nodes = np.r_[state["temperature"], state["bottom_temperature"]]
    require(state["converged"] and state["status"] == state["iterations"] == 0
            and state["physics_valid"] and state["domain_valid"] and state["convective_mask"] == mask.tolist()
            and np.max(abs(nodes-t)) < 1.e-9, "Native solver did not certify the proposed root")
    checkpoint("native")
    y = np.log(nodes)
    q, j = forward(y, p, derivative=True)
    radiative = np.asarray(state["radiative_flux"])
    flux_error = float(np.max(abs(q[:n]-(radiative-internal))))
    require(flux_error <= .001 and np.max(abs(q[n:]-state["stability_residual"])) < 1.e-8,
            "Native and blocked physics differ")
    dt, _, margin, residual = response(q, j, mask, nodes)
    checkpoint("sensitivity")
    return dict(parameters=p, temperature=nodes, path=path, native=state, flux_error=flux_error,
                q=q, jacobian=j, margin=margin, defect=residual, temperature_response=dt)


def control(base, row, seed):
    x, p, q, j, mask = seed
    t = np.exp(x)
    dt, a, _, _ = response(q, j, mask, t)
    original = read(SENSITIVITY)
    ref = original["runs"][0]
    require(original["temperature_checks_passed"] and ref["case"]["parameters"] == row["parameters"]
            and ref["temperature_derivative_check_passed"] and not mask.any(),
            "Unpaired nominal reference")
    column = float(np.max(abs(q[:len(t)]-(np.array(row["state"]["radiative_flux"])-base.internal_flux))))
    matrix = float(np.max(abs(a-ref["residual_jacobian"])/(1.e-4+1.e-4*abs(a))))
    derivative = float(np.max(abs(dt-ref["temperature_response"])/(.005+.005*abs(dt))))
    require(column < .001 and matrix <= 1. and derivative <= 1., "Nominal root or sensitivity changed")
    return dict(flux_difference=column, matrix_error=matrix, temperature_error=derivative)


def fit_round(metadata, bank):
    t, lo, hi, sigma = (np.asarray(metadata[k]) for k in ("parameters", "prior_lower", "prior_upper", "sigma"))
    if not bank:
        return [t], []
    injected = bank[tuple(t)][0]

    def lookup(p):
        if tuple(p) not in bank:
            raise recovery.Pending
        return bank[tuple(p)]
    return recovery.fits(t, lo, hi, injected, sigma, lookup, synthetic._uncertainty)


def run(record, checkpoint):
    report = dict(inputs=list(map(pin, FILES)), scipy=scipy.__version__, numpy=np.__version__,
                  scope="P7 nominal CPU test with the supplied errors. No observational fit or HMC.")
    with setup.opened(report, checkpoint) as (column, context, row):
        require(column.pressure.size == 32 and len(column.ckd) == 8, "Changed P7 grid")
        forward = blocks.prepare(column, context)
        native = host.host_solver(column.solver_arguments, dict(column.solver_options, max_iterations=1,
            max_active_set_iterations=1, valid_temperature=column.temperature_valid),
            context.bind(column.evaluate, column))
        p = np.array(row["parameters"])
        x = np.log(np.r_[row["state"]["temperature"], row["state"]["bottom_temperature"]])
        mask = np.array(row["state"]["convective_mask"])
        q, jac = forward(x, p, derivative=True)
        seed = (x, p, q, jac, mask)
        report.update(control=control(column, row, seed), internal_flux=float(column.internal_flux))
        record("model", report=report, x=x, q=q, matrix=jac, mask=mask)
        checkpoint("root_control")
        bank = {}
        with model.accepted_coefficient_reader(column, report):
            while True:
                points, results = fit_round(report, bank)
                if not points:
                    break
                record("batch", points=points, size=len(bank))
                roots = []
                for point in points:
                    checkpoint(f"solve {point.tolist()}")
                    root = solve(seed, point, forward, native, report["internal_flux"], checkpoint)
                    record("root", **root)
                    roots.append(root)

                def on_chunk(i, count):
                    if i == 1 or i % 5 == 0 or i == count:
                        checkpoint(f"resolved {i}/{count}")

                prediction, jacobians, details = spectra.branch_spectra(
                    column, [r["temperature"] for r in roots], points,
                    [r["temperature_response"] for r in roots], np.arange(len(roots)), on_chunk=on_chunk)
                require(details["all_chunk_coefficients_verified"] and details["chunk_count"] == 84
                        and details["resolving_power"] == 700. and not np.any(details["splitting_clip_counts"])
                        and np.isfinite(prediction).all() and np.isfinite(jacobians).all(),
                        "Invalid resolved response")
                if not bank:
                    sigma = np.asarray(report["sigma"])
                    discrepancy = np.max(abs((prediction[0]-row["prediction"])/sigma))
                    delta = np.linalg.norm((jacobians[0]-row["spectral_jacobian"])/sigma[:, None], axis=0)
                    scaled = delta/np.maximum(1., np.linalg.norm(jacobians[0]/sigma[:, None], axis=0))
                    record("reference", spectrum_sigma=discrepancy, jacobian_relative=scaled)
                    require(discrepancy <= 1.e-6 and np.max(scaled) <= 1.e-4, "Unreproduced P7 injection")
                record("resolved", points=points, prediction=prediction, response=jacobians, diagnostics=details)
                for point, value, jac in zip(points, prediction, jacobians, strict=True):
                    require(tuple(point) not in bank, "Duplicate exact request")
                    bank[tuple(point)] = value, jac
                checkpoint(f"measurements {len(bank)}")
    require(all(report[k]["restored"] for k in ("execution_adapter", "merged_continuation_execution",
            "diffgrid_compatibility", "coefficient_compatibility")), "Unrestored P7 adapter")
    for item in report["inputs"]:
        verify(item)
    record("complete", fits=results, report=report, passed=all(row["passed"] for row in results),
           evaluations=len(bank), hmc_ready=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    start = monotonic()
    with args.output.open("x") as stream:
        def checkpoint(stage):
            print(round(monotonic()-start, 2), stage, flush=True)

        def record(event, **fields):
            print(json.dumps(serializable(dict(event=event, elapsed_s=monotonic()-start, **fields)),
                             allow_nan=False), file=stream, flush=True)

        try:
            run(record, checkpoint)
        except Exception as error:
            record("failed", error=str(error))
            raise
