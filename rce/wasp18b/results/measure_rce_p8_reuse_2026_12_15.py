"""Run identical independent flux tests with explicit band coordinates.

Tree positions retain the same predictor, active constraints and convergence
checks. The extra secant update only proposes trials within a single solve.
The shared pressure grids keep their original nonlinear correction routine.
"""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import _rce_p8_independent_2026_12_15 as blocks
import _rce_p8_implicit_2026_12_15 as response
import measure_rce_p8_common_grid_2026_12_15 as grid
import measure_rce_p8_resolved_2026_12_15 as resolved
from measure_rce_p8_resolved_2026_12_15 import base, dense, execute, pin, read, require, verify

EXTRA = [__file__, blocks.__file__, response.__file__, resolved.__file__, grid.__file__]


def secant(a, p, evaluate, accepted, shift, *, budget=16):
    """Accelerate the correction while testing the original chord error."""
    x, mask = dense.branch.predict(a, p)
    matrix = a.jac
    for index in range(budget):
        t = np.exp(x)
        require(np.isfinite(t).all() and np.max(abs(t-a.t)) < shift, "Local branch guard reached")
        q = evaluate(x, p)
        correction, mask = dense.branch.active_step(q, a.jac, mask)
        error = float(np.max(abs(t*correction)))
        done = bool(accepted(x, q, mask) and error <= 2.e-8)
        yield dict(x=x.tolist(), q=q.tolist(), mask=mask.tolist(), error_K=error, converged=done)
        if done:
            return
        if index:
            d = x-previous
            if d@d > 0.:
                matrix = matrix + np.outer(q-last-matrix@d, d)/(d@d)
                proposal, active = dense.branch.active_step(q, matrix, mask)
                if np.array_equal(mask, active) and max(abs(t*proposal)) <= 2.*error:
                    correction = proposal
        previous, last = x, q
        x = x+correction
    raise ValueError("Branch correction budget exhausted")


def secant_control(source):
    """Check independent cold starts against the measured local affine system."""
    saved = read(source)
    a = base.checked.anchor(saved["branch"])
    with np.load(verify(saved["temperature_matrix"])) as record:
        matrix, q, x = record["jacobian"], record["quantities"], record["log_temperature"]
    point = saved["points"][0]
    theta = np.array(point["parameters"])

    def linear(trial, p):
        require(np.array_equal(p, theta), "Unexpected affine request")
        return q+matrix@(trial-x)

    def mask(_, __, active):
        return np.array_equal(active, point["mask"])

    results = []
    for solve in (dense.branch.correction_path, secant):
        rows = list(solve(a, theta, linear, mask, saved["shift_guard_K"]))
        err = float(max(abs(np.exp(rows[-1]["x"])-np.exp(x))))
        require(rows[-1]["converged"] and err <= 1.e-6, "Affine solve changed")
        results.append(dict(calls=len(rows), error_K=err))
    return dict(branch=a.branch, measured=pin(source), fixed=results[0], secant=results[1])


def controls(paths, references):
    if references:
        result = base.controls(paths, references)
        result["nonlinear_controls"] = [secant_control(path) for path in references]
        files = resolved.FILES
    else:
        result = grid.controls(paths)
        files = grid.FILES
    result["inputs"] = base.checked.setup.unique_inputs([*result["inputs"], *map(pin, [*EXTRA, *files])])
    return result


def run(args, report, save):
    original = dense.protocol.independent_fluxes
    measure = base.measure
    chord = dense.branch.correction_path
    common = "layers" in read(args.request)
    with (patch.object(dense.protocol, "independent_fluxes", blocks.reuse(original)),
          patch.object(base, "measure", response.checked(measure))):
        if common:
            grid.run(args, report, save)
        else:
            with patch.object(dense.branch, "correction_path", secant):
                base.run(args, report, save)
    require(dense.branch.correction_path is chord and dense.protocol.independent_fluxes is original
            and base.measure is measure,
            "Unrestored physical binding")
    report.update(shared_execution_restored=True)


def audit_root(path):
    saved = read(path)
    require(saved["shared_execution_restored"] and all(pin(f) in saved["inputs"] for f in EXTRA),
            "Changed execution or sources")
    if saved["schema_version"] == grid.SCHEMA:
        result = grid.audit(path)
        a = grid.load(verify(saved["request"]))
    else:
        with patch.object(dense.branch, "correction_path", secant):
            result = base.audit_root(path)
        a = base.checked.anchor(saved["branch"])
    direct = response.validate(a, saved)
    require(direct == saved["direct_checks"], "Changed joint checks")
    result["inputs"] = base.checked.setup.unique_inputs(
        [*result["inputs"], *map(pin, EXTRA), saved["direct_measurements"]])
    return dict(result, shared_flux_checks=blocks.validate(saved), direct_checks=direct)


def spec_driver(source):
    root = read(source)
    if root["schema_version"] == grid.SCHEMA:
        return grid.RESPONSE, grid.spectrum, grid.FILES
    require(root["schema_version"] == base.SCHEMA, "Unexpected column")
    step = read(verify(root["request"]))["step"]
    require(step in (2, 3), "Unexpected spectral request")
    return dense.SPECTRUM_SCHEMA, resolved.capture if step == 2 else dense.run_spectrum, resolved.FILES


def audit_spectrum(path):
    _, fn, _ = spec_driver(verify(read(path)["root"]))
    audit = {grid.spectrum: grid.audit_spectrum, resolved.capture: resolved.audit_spectrum,
             dense.run_spectrum: dense.audit_spectrum}[fn]
    return audit(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("controls", "run", "audit-root", "spectrum", "audit-spectrum"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--request", type=Path)
    parser.add_argument("--requests", type=Path, nargs="+")
    parser.add_argument("--references", type=Path, nargs="+")
    parser.add_argument("--branch", choices=("a", "b"))
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--max-seconds", type=float, default=21600)
    args = parser.parse_args()
    if args.mode == "run":
        schema, files = (grid.SCHEMA, grid.FILES) if "layers" in read(args.request) else (base.SCHEMA, resolved.FILES)
        execute(args, schema, run, [*files, *EXTRA, args.request])
    elif args.mode == "spectrum":
        schema, fn, files = spec_driver(args.source)
        execute(args, schema, fn, [*files, *EXTRA])
    else:
        if args.mode == "controls":
            result = controls(args.requests, args.references)
        else:
            result = (audit_root if args.mode == "audit-root" else audit_spectrum)(args.source)
        with args.output.open("x") as stream:
            print(json.dumps(dict(result, status="complete", hmc_ready=False), indent=2, allow_nan=False), file=stream)
