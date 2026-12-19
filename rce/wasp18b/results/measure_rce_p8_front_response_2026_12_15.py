"""Use a fresh physical matrix at a separately certified C482 front.

The matrix transported from the previous experiment only proposes the
central correction. All other states use the new matrix. The last spectrum
repeats B as a detector control at exactly the same physical parameters.
"""

import argparse
from contextlib import contextmanager
import gc
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import measure_rce_p8_common_grid_2026_12_15 as grid
import measure_rce_p8_local_2026_12_15 as local
from measure_rce_p8_common_grid_2026_12_15 import ROOT, checked, dense, execute, physical, pin, read, require, verify

FRONT = ROOT/"results/rce_p8_front_2026_12_15_shared_a.json"
AUDIT = FRONT.with_name(FRONT.stem+"_audit.json")
REVIEW = ROOT/"mceg/studies/wasp18b/front.json"
BASE = ROOT/"results/rce_p8_corrected_checks_2026-12-06_b_spectrum.npz"
FILES = [*grid.FILES, *local.FILES, local.shifted.trial.__file__, __file__, BASE, FRONT, AUDIT, REVIEW]
SCHEMA = "exojax.p8-front-response/1"
SPECTRUM = "exojax.p8-front-spectrum/1"
NAME = "f170"


def reference(b):
    require(read(checked.ARCHIVE)["archive"][str(BASE.relative_to(ROOT))] == pin(BASE)["sha256"],
            "Changed B spectrum")
    with np.load(BASE) as z:
        require(np.array_equal(z["parameters"][0], b.p) and np.array_equal(z["temperature_K"][0], b.t),
                "B detector reference does not match B")
        return dict(reference_t=b.t, prediction=z["prediction"][0], sigma=z["sigma"],
                    observed=z["observed"], reference_j=z["spectral_jacobian"],
                    reference_dt=z["temperature_response"])


def anchor():
    b, _, _, matrix = local.shifted.trial.design()
    value, audit, record = map(read, (FRONT, AUDIT, REVIEW))
    require(record["all_verified"] and record["native_roots"] == 1 and not record["original_A_verified"]
            and audit["evidence_audit_passed"] and audit["root_verified"] and pin(FRONT) in audit["inputs"]
            and audit["comparison"] == value["comparison"] == record["comparison"]
            and value["branch"] == "front170" and np.array_equal(value["fixed_parameters"], b.p)
            and value["model_fingerprint"] == b.saved["model_fingerprint"]
            and value["variant_case"] == b.saved["variant_case"], "Unverified local front")
    for path in (FRONT, AUDIT):
        require(record["archive"][str(path.relative_to(ROOT))] == pin(path)["sha256"], "Stale front")
    row, = value["points"]
    start = row["path"][-1]
    t = np.array(row["temperature_K"])
    require(np.array_equal(np.exp(start["x"]), t) and start["converged"]
            and 1+np.argmin(np.diff(t)) == 170 and 1+np.argmin(np.diff(b.t)) == 176,
            "Unexpected front identities")
    inputs = checked.setup.unique_inputs([*b.inputs, *map(pin, FILES)])
    return SimpleNamespace(branch=NAME, layers=482, descriptor=dict(source=pin(FRONT), audit=pin(AUDIT)),
        saved=b.saved, config=b.config, target=b.target, p=b.p, t=t, x=np.array(start["x"]), jac=matrix,
        q=np.array(start["q"]), mask=np.array(row["mask"]), inputs=inputs, **reference(b))


def request(a):
    return dict(branch=NAME, layers=482, parameters=a.p.tolist(), direction=grid.DIRECTION.tolist(),
        widths=list(dense.STEPS), source=pin(FRONT), audit=pin(AUDIT), review=pin(REVIEW), replay=pin(BASE),
        inputs=a.inputs, hmc_ready=False)


def load(path):
    a = anchor()
    require(read(path) == request(a), "Changed response design")
    return a


@contextmanager
def detector():
    def replay(path):
        a = load(path)
        # Only the sixth row is the reference spectrum. The other five
        # temperatures and the derivative come from this run's own arrays.
        return SimpleNamespace(**dict(vars(a), t=a.reference_t))

    with patch.multiple(grid, load=replay, FILES=FILES, RESPONSE=SPECTRUM):
        yield


def correct(a, x, p, evaluate, engine, checkpoint, index):
    row = dict(index=index)
    grid.correct(a, x, p, evaluate, engine, checkpoint, row)
    require(all(1+np.argmin(np.diff(np.exp(r["x"]))) == 170 for r in row["path"]), "Different front")
    return row


def run(args, report, save):
    import jax

    a = load(args.request)
    require(a.branch == args.branch, "Other branch")
    report.update(request=pin(args.request), direction=grid.DIRECTION.tolist(), layers=a.layers,
                  fixed_parameters=a.p.tolist(), points=[], changed_interfaces=[])
    with checked.prepared(a, args, report, save) as phys:
        engine = phys.physics.engine
        first = correct(a, a.x, a.p, phys.evaluate, engine, phys.checkpoint, 0)
        report["points"].append(first)
        dense.response(a, phys, a.p, first, args, report)
        with np.load(verify(report["temperature_matrix"])) as data:
            a.jac = data["jacobian"]
        gc.collect()
        jax.clear_caches()
        for i, (x, p) in enumerate(grid.probes(a, first, report["measurements"]), 1):
            row = correct(a, x, p, phys.evaluate, engine, phys.checkpoint, i)
            report["points"].append(row)
        original = dense.protocol.independent_fluxes
        with patch.object(dense.protocol, "independent_fluxes", local.bands.reuse(original)):
            fluxes = physical.certify(phys, args, report)
        require(dense.protocol.independent_fluxes is original, "Unrestored energy calculation")
        report["comparison"] = dense.root_metrics(a, report, fluxes)
        report["shared_execution_restored"] = True


def check_matrix(a, saved, engine):
    x, q, matrix = dense.protocol.prior_audit.matrix_controls(
        saved, saved["temperature_matrix"], saved["temperature_jvp_checks"], engine)
    center = saved["points"][0]["path"][-1]
    require(np.array_equal(x, center["x"]) and np.array_equal(q, center["q"]), "Changed matrix")
    with np.load(verify(saved["measurements"])) as z:
        fixed, forcing = z["fixed_checks"], z["forcing"]
        err = np.max(abs((fixed[:, 1]-fixed[:, 0]).T/2.e-5-forcing)/(1.e-4+1.e-4*abs(forcing)), axis=0)
        residual, u = dense.joint.equation_rows(q, a.mask, matrix)
        _, b = dense.joint.equation_rows(q, a.mask, forcing)
        dx = z["log_temperature_response"]
        defect = np.max(abs(u@dx+b), axis=0)/(1.e-10+1.e-8*np.max(abs(b), axis=0))
        require(np.array_equal(z["a"], u) and np.array_equal(z["b"], b) and np.array_equal(a.mask, z["mask"])
                and np.array_equal(err, saved["parameter_jvp_checks"]) and np.max(defect) <= 1.
                and np.array_equal(defect, saved["implicit_linear_error"])
                and np.array_equal(np.exp(x)[:, None]*dx, z["temperature_response"])
                and saved["temperature_error_K"] == float(np.max(abs(np.exp(x)*np.linalg.solve(u, -residual)))),
                "Changed front response")
    for key, expected in dense.linear_energy(a, x, a.mask, matrix).items():
        np.testing.assert_allclose(saved["thermal"][key], expected, rtol=1.e-7, atol=1.e-12)
    return matrix


def audit(path):
    saved = read(path)
    a = load(verify(saved["request"]))
    require(saved["schema_version"] == SCHEMA and saved["branch"] == NAME and saved["layers"] == 482
            and np.array_equal(saved["fixed_parameters"], a.p) and np.array_equal(saved["direction"], grid.DIRECTION)
            and len(saved["points"]) == 5 and saved["shared_execution_restored"], "Changed front design")
    engine, fluxes = physical.physical_audit(a, saved, FILES)
    matrix = check_matrix(a, saved, engine)
    probes = grid.probes(a, saved["points"][0], saved["measurements"])
    for i, (x, p) in enumerate([(a.x, a.p), *probes]):
        row = saved["points"][i]
        steps = iter(row["path"])
        if i:
            a.jac = matrix
        derived = correct(a, x, p, lambda *_: np.asarray(next(steps)["q"]), engine, lambda _: None, i)
        require(next(steps, None) is None and all(row[k] == v for k, v in derived.items()), "Changed local solve")
    result = dense.root_metrics(a, saved, fluxes)
    require(result == saved["comparison"], "Changed root checks")
    return dict(evidence_audit_passed=True, root_verified=result["passed"], comparison=result, branch=a.branch,
        layers=a.layers, shared_flux_checks=local.bands.validate(saved),
        inputs=[pin(path), saved["request"], *map(pin, FILES), saved["measurements"], saved["temperature_matrix"],
                saved["independent_measurements"], *[e["measurements"] for e in saved["temperature_jvp_checks"]]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("run", "audit-root", "spectrum", "audit-spectrum"), required=True)
    parser.add_argument("--branch", choices=(NAME,))
    for arg in ("request", "source", "audit", "output", "stop-file"):
        parser.add_argument("--"+arg, type=Path, required=arg == "output")
    parser.add_argument("--max-seconds", type=float, default=10800)
    args = parser.parse_args()
    with detector():
        if args.mode == "run":
            execute(args, SCHEMA, run, FILES)
        elif args.mode == "spectrum":
            execute(args, SPECTRUM, grid.spectrum, FILES)
        else:
            result = (audit if args.mode == "audit-root" else grid.audit_spectrum)(args.source)
            with args.output.open("x") as out:
                print(json.dumps(dict(result, status="complete", hmc_ready=False),
                                 indent=2, allow_nan=False), file=out)
