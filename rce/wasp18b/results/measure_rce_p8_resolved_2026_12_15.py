"""Retain inputs of the unchanged global instrument operator at one tree leaf.

Keep the measured response and numerical certificates on the original path.
Extra arrays permit independent instrument trials without another RCE solve.
"""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import measure_rce_p8_krylov_2026_12_15 as base
from measure_rce_p8_krylov_2026_12_15 import ROOT, dense, execute, pin, read, require, verify


FILES = [*base.FILES, __file__, ROOT/"examples/_rce_wasp18b_streaming.py",
         ROOT/"examples/_rce_observation.py", ROOT/"examples/_rce_wasp18b.py"]


def recorder(fn, arrays):
    def record(column, *args, **kwargs):
        plan = type(column.resolved_stream)
        original = plan.prediction
        rows = []

        def predict(self, target, flux, resolving_power=None):
            out = original(self, target, flux, resolving_power)
            require(target is column and resolving_power == 700., "Unexpected response input")
            if not rows:
                arrays.update(nu=np.asarray(self.nu), pixels=np.asarray(target.pixel_nu),
                              weights=np.asarray(target.W), area=np.asarray(target.area_ratio),
                              star_nu=np.asarray(target.stellar.nu_cm1),
                              star_flux=np.asarray(target.stellar.surface_flux_per_cm1))
            rows.append(np.asarray(flux).copy())
            return out

        with patch.object(plan, "prediction", predict):
            result = fn(column, *args, **kwargs)
        n = len(result[0])
        require(plan.prediction is original and len(rows) == n+3 and len(result[1]) == 1,
                "Unexpected prediction order or unrestored response")
        arrays.update(spectra=np.stack(rows[:n]), tangents=np.stack(rows[n:]))
        return result
    return record


def capture(args, report, save):
    module = dense.spectral.spectra
    original, arrays = module.branch_spectra, {}
    with patch.object(module, "branch_spectra", recorder(original, arrays)):
        dense.run_spectrum(args, report, save)
    require(module.branch_spectra is original, "Unrestored spectrum")
    report["resolved_inputs"] = dense.arrays(args, "_resolved", **arrays)
    report["response_recording_restored"] = True


def replay(data, resolution):
    from _rce_wasp18b import response_samples
    from _rce_observation import pixel_flux_ratio

    star = response_samples(data["star_nu"], data["star_flux"], data["pixels"], resolution)

    def predict(f):
        planet = response_samples(data["nu"], f, data["pixels"], resolution)
        return np.asarray(pixel_flux_ratio(data["weights"], planet, star, data["area"]))

    return np.stack(list(map(predict, data["spectra"]))), np.stack(list(map(predict, data["tangents"]))).T


def audit_spectrum(path):
    import jax
    jax.config.update("jax_enable_x64", True)
    result = dense.audit_spectrum(path)
    saved = read(path)
    require(saved["response_recording_restored"] and pin(__file__) in saved["inputs"],
            "Missing resolved response provenance")
    with np.load(verify(saved["resolved_inputs"])) as z, np.load(verify(saved["measurements"])) as m:
        pred, jac = replay(dict(z), 700.)
        original = np.vstack((m["prediction"], m["anchor_prediction"]))
        delta = float(np.max(abs(pred-original)/m["sigma"]))
        dj = float(np.max(abs(jac-m["spectral_jacobian"])/m["sigma"][:, None]))
    require(delta < 1.e-6 and dj < 1.e-6, "Missing resolved row or changed instrument")
    return dict(result, resolved_inputs=saved["resolved_inputs"], response_error_sigma=delta,
                jacobian_error_per_sigma=dj)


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
        execute(args, base.SCHEMA, base.run, [*FILES, args.request])
    elif args.mode == "spectrum":
        execute(args, dense.SPECTRUM_SCHEMA, capture, FILES)
    else:
        if args.mode == "controls":
            result = base.controls(args.requests, args.references)
            result["inputs"] = base.checked.setup.unique_inputs([*result["inputs"], *map(pin, FILES)])
        elif args.mode == "audit-root":
            result = base.audit_root(args.source)
        else:
            result = audit_spectrum(args.source)
        with args.output.open("x") as stream:
            print(json.dumps(dict(result, status="complete", hmc_ready=False), indent=2, allow_nan=False), file=stream)
