"""Use fresh joint actions at tree leaves after the dense validation point."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np

import measure_rce_p8_transition_2026_12_15 as dense
from _rce_wasp18b_p8_check import execute
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify


joint, checked = dense.joint, dense.checked
response = dense.load(ROOT / "tools/rce/response.py", "rce_response")
limiter = dense.load(ROOT / "tools/rce/limiter.py", "rce_limiter")
FILES = [*dense.FILES, __file__, response.__file__, limiter.__file__]
SCHEMA = "exojax.p8-joint-response/1"


def active(q, mask, values):
    if values.ndim == 1:
        return joint.equation_rows(q, mask, values[:, None])[1][:, 0]
    return joint.equation_rows(q, mask, values)[1]


def control(a, point=None):
    """Compare with a full measured matrix and three independent dense solves."""
    if point is None:
        t, mask, q, matrix, forcing = a.t, a.mask, a.q, a.jac, a.forcing
        old = a.saved["matrices"][-1]["measurements"]
        with np.load(verify(old)) as data:
            ref = data["jacobian"]
        sources = [old, a.descriptor["source"]]
    else:
        audit_path = point.with_name(point.stem + "_audit.json")
        saved, review = read(point), read(audit_path)
        require(saved["schema_version"] == dense.ROOT_SCHEMA and saved["branch"] == a.branch
                and saved["model_fingerprint"] == a.saved["model_fingerprint"]
                and review["root_verified"] and review["evidence_audit_passed"]
                and pin(point) in review["inputs"], "Invalid dense reference")
        with np.load(verify(saved["temperature_matrix"])) as data:
            t, q, matrix = np.exp(data["log_temperature"]), data["quantities"], data["jacobian"]
        with np.load(verify(saved["measurements"])) as data:
            mask, forcing = data["mask"], data["forcing"]
        ref = a.jac
        sources = [pin(point), pin(audit_path), saved["temperature_matrix"], saved["measurements"]]
    b = active(q, mask, forcing)
    u = active(q, mask, matrix)
    dx, records = response.implicit(t, active(q, mask, ref), b, lambda x, j: u @ x + b[:, j])
    expected = t[:, None] * np.linalg.solve(u, -b)
    error = abs(t[:, None]*dx-expected)
    normalized = np.max(error / (.005 + .005*abs(expected)))
    require(normalized < .001 and sum(r["passed"] for r in records) == 3, "Inaccurate joint response")
    return dict(branch=a.branch, inputs=sources, parameters=3, actions=len(records),
        maximum_absolute_error=float(error.max()), normalized_error=float(normalized),
        maximum_balance=max(r["balance"] for r in records if r["passed"]))


def controls(paths, references):
    cases = dense.controls(paths)
    checks = [control(checked.anchor(b)) for b in "ba"]
    checks.extend(control(checked.anchor(read(p)["branch"]), p) for p in references)
    require({read(p)["branch"] for p in paths} <= {read(p)["branch"] for p in references},
            "Test the response against a measured full matrix on each requested grid")
    cases.update(dense_checks=checks, inputs=checked.setup.unique_inputs([*cases["inputs"], *map(pin, FILES)]))
    return cases


def measure(a, phys, args, report):
    """All primary derivatives use the same streaming JVP as the full protocol."""
    import jax

    point = report["points"][0]
    x, q = (np.asarray(point["path"][-1][k]) for k in ("x", "q"))
    t, p, mask = np.exp(x), np.asarray(point["parameters"]), np.asarray(point["mask"])
    fixed = []
    for j, axis in enumerate(np.eye(3)):
        fixed.append([phys.evaluate(x, p + sign*1.e-5*axis) for sign in (-1, 1)])
        phys.checkpoint("fixed_" + str(j))
    gc.collect()
    jax.clear_caches()
    evaluate = joint.prepare_split(phys.column, phys.context, phys.views, phys.physics.engine.split)
    vectors, primals, tangents = [], [], []

    def action(v, k):
        direction = np.r_[v, np.eye(3)[k]]
        primal, derivative, valid = evaluate(np.r_[x, p], direction)
        require(valid and np.max(abs(primal-q)) < .001, "Fresh primal or domain mismatch")
        vectors.append(direction)
        primals.append(primal)
        tangents.append(derivative)
        phys.checkpoint(f"joint_{len(vectors)}_axis_{k}")
        return derivative

    forcing = np.column_stack([action(np.zeros(len(t)), j) for j in range(3)])
    dx, records = response.implicit(t, active(q, mask, a.jac), active(q, mask, forcing),
                                   lambda v, j: active(q, mask, action(v, j)))
    report.update(iterations=records, measurements=dense.arrays(args, "_response",
        temperature_response=t[:, None]*dx, log_temperature_response=dx, fixed_checks=fixed,
        directions=vectors, primals=primals, tangents=tangents, mask=mask, forcing=forcing))
    phys.checkpoint("verified_actions_saved")


def assess(a, saved, fluxes):
    points = saved["points"]
    center = points[0]
    x, q = (np.array(center["path"][-1][k]) for k in ("x", "q"))
    t, mask = np.exp(x), np.array(center["mask"])
    with np.load(verify(saved["measurements"])) as z:
        dt, dx = z["temperature_response"], z["log_temperature_response"]
        fixed, forcing = z["fixed_checks"], z["forcing"]
        vectors, primals, tangents = z["directions"], z["primals"], z["tangents"]
        require(np.array_equal(mask, z["mask"]) and np.array_equal(dt, t[:, None]*dx)
                and np.array_equal(forcing, tangents[:3].T)
                and np.array_equal(vectors[:3], np.c_[np.zeros((3, len(t))), np.eye(3)])
                and primals.shape == tangents.shape == (len(vectors), len(q))
                and np.max(abs(primals-q)) < .001 and np.isfinite(tangents).all(),
                "Unpaired joint derivatives")
    index = 3

    def replay(v, j):
        nonlocal index
        require(np.array_equal(vectors[index], np.r_[v, np.eye(3)[j]]), "Changed JVP request")
        index += 1
        return active(q, mask, tangents[index-1])

    result, records = response.implicit(t, active(q, mask, a.jac), active(q, mask, forcing), replay)
    require(index == len(vectors) and np.array_equal(result, dx)
            and saved["iterations"] == records, "Incomplete response replay")
    jac_error = np.max(abs((fixed[:, 1]-fixed[:, 0]).T/2.e-5 - forcing)/(1.e-4 + 1.e-4*abs(forcing)), axis=0)
    errors, differences = [], []
    expected = dt @ saved["direction"]
    for row, flux in zip(points, fluxes, strict=True):
        state = row["native_state"]
        require(np.max(abs(flux[3] - state["radiative_flux"])) < .001, "Disjoint flux sum changed")
        errors.append(float(np.max(abs(flux[3]+state["convective_flux"]-saved["internal_flux_cgs"]))))
    for i, h in enumerate(dense.STEPS):
        lo, hi = points[1+2*i:3+2*i]
        fd = (np.asarray(hi["temperature_K"]) - lo["temperature_K"]) / (2*h)
        differences.append(float(np.max(abs(fd-expected)/(.005+.005*abs(expected)))))
    p = a.saved["pressure_nodes_bar"]
    distance, cells = limiter.first_change(p, x, expected/t)
    same = all(r["mask"] == center["mask"] for r in points)
    passed = same and max(errors) <= .1 and max(differences) <= 1. and np.max(jac_error) <= 1.
    return dict(passed=bool(passed), same_local_mask=same, independent_flux_errors_cgs=errors,
                minimum_margin=min(r["native_criteria"]["minimum_complementarity_margin"] for r in points),
                parameter_jvp_checks=jac_error.tolist(), temperature_difference_errors=differences,
                first_minmod_step=distance, first_minmod_cells=cells,
                actions=len(records), fresh_eigensystem=False)


def run(args, report, save):
    import jax
    import jax.numpy as jnp
    from rce_wasp18b_validation import serializable

    a = checked.anchor(args.branch)
    points, direction, shift = dense.design(a, args.request)
    report.update(request=pin(args.request), direction=direction.tolist(), shift_guard_K=shift, points=[],
        model_fingerprint_role="Frozen physical anchor. Each measurement carries its actual parameters.",
        scope="Local physical derivatives by joint JVPs. No new eigenvalue or global regularity test.")
    with checked.prepared(a, args, report, save) as phys:
        require(np.array_equal(phys.column.temperature_range, a.saved["temperature_range_K"]), "Changed domain")
        report.update(anchor_parameters=a.p.tolist(), fixed_parameters=points[0].tolist())
        for i, p in enumerate(points):
            row = dict(index=i)
            report["points"].append(row)
            dense.solve(a, phys, p, shift, row)
        center = report["points"][0]
        report["changed_interfaces"] = (np.flatnonzero(a.mask != center["mask"])+1).tolist()
        measure(a, phys, args, report)
        gc.collect()
        jax.clear_caches()
        engine = phys.physics.engine
        t0 = np.array(center["temperature_K"])
        solve, _, evaluation = engine.finalizer.bind_native(phys.column, phys.context, t0, np.array(center["mask"]))
        report["native_physical_binding"] = engine.checked_binding(evaluation, phys.column, phys.views)
        for row in report["points"]:
            t, p, mask = (jnp.asarray(row[k]) for k in ("temperature_K", "parameters", "mask"))
            native = jax.block_until_ready(solve(p, (t[:-1], t[-1], mask)))
            state = serializable(native._asdict())
            criteria = engine.finalizer.native_criteria(state, np.asarray(t), np.asarray(mask), phys.column.internal_flux)
            row.update(native_state=state, native_criteria=criteria)
            phys.checkpoint("native_" + str(row["index"]))
        del solve, evaluation
        gc.collect()
        jax.clear_caches()
        phys.physics.frozen.physical_controls(phys.column, phys.context, phys.views, engine.split,
            t0, jnp.asarray(points[0]), args, report, phys.checkpoint)
        fluxes = dense.protocol.independent_fluxes(phys.column, phys.context, phys.views, phys.physics,
                                                   report["points"], phys.checkpoint, report)
        report["independent_measurements"] = dense.arrays(args, "_flux", fluxes=fluxes)
        report["comparison"] = assess(a, report, fluxes)


def audit_root(path):
    saved = read(path)
    a = checked.anchor(saved["branch"])
    physics = checked.common.corrected.load_physics()
    engine = physics.engine
    dense.verify_sources(saved, physics)
    engine.contexts_restored(saved)
    physics.worker.lifetime.validate_record(saved["matrix_buffer_lifetime"], control=physics.worker.CONTROL)
    physics.stellar.batching.validate_record(saved["stellar_spectral_batch"],
        control=physics.setup["stellar_batch_execution"]["control"]["path"], band_batch=512)
    checked.common.corrected.bounded_thermal.validate(saved[checked.common.corrected.bounded_thermal.FIELD])
    points, direction, shift = dense.design(a, verify(saved["request"]))
    require(saved["schema_version"] == SCHEMA and all(pin(f) in saved["inputs"] for f in FILES)
            and saved["source_profile"] == a.descriptor["source"] and saved["source_profile_audit"] == a.descriptor["audit"]
            and saved["model_fingerprint"] == a.saved["model_fingerprint"]
            and saved["variant_case"] == a.saved["variant_case"] and saved["opacity_correction"] == read(checked.common.MODEL)
            and np.array_equal(points[0], saved["fixed_parameters"]) and np.array_equal(direction, saved["direction"])
            and saved["anchor_replay_error"] < .001 and saved["shift_guard_K"] == shift
            and all(p in saved["inputs"] for p in a.inputs), "Altered physical request")
    for key in ("physical_binding", "native_physical_binding", "evaluation"):
        require(saved[key]["tables"] == a.saved["physical_binding"]["tables"]
                and len(saved[key]["tables"]) == 32, "Changed physical operand")
    for key, value in a.saved["provenance"].items():
        other = saved["provenance"][key]
        if key == "execution_adapter":
            require(all(other[k] == v for k, v in value.items() if k != "bindings"), "Changed adapter")
        else:
            require(other == value, "Changed physical runtime")
    for p, row in zip(points, saved["points"], strict=True):
        require(np.array_equal(row["parameters"], p), "Changed point")
        observed = iter(row["path"])

        def replay(x, theta):
            entry = next(observed)
            np.testing.assert_allclose(x, entry["x"], atol=1.e-13, rtol=0.)
            require(np.array_equal(theta, p), "Invalid parameter")
            return np.asarray(entry["q"])

        def accepted(x, q, mask):
            valid = engine.state_metrics(x, q, a.t, a.saved["temperature_range_K"])["strict_candidate"]
            return valid and np.array_equal(engine.candidate_mask(q), mask)

        steps = list(dense.branch.correction_path(a, p, replay, accepted, shift))
        require(steps == row["path"] and steps[-1]["mask"] == row["mask"], "Changed branch correction")
        q, t = np.array(steps[-1]["q"]), np.exp(steps[-1]["x"])
        native = row["native_state"]
        require(np.array_equal(t, row["temperature_K"]) and
                engine.finalizer.native_criteria(native, t, np.array(row["mask"]), saved["internal_flux_cgs"])
                == row["native_criteria"], "Invalid native equilibrium")
        np.testing.assert_allclose(np.asarray(native["radiative_flux"])-saved["internal_flux_cgs"],
                                   q[:len(t)], rtol=0., atol=.001)
        np.testing.assert_allclose(native["stability_residual"], q[len(t):], rtol=0., atol=1.e-8)
    center = saved["points"][0]
    require(saved["changed_interfaces"] == (np.flatnonzero(a.mask != center["mask"])+1).tolist(),
            "Changed convective fronts")
    expected = []
    for name, count, _ in checked.common.branch.spectral_sizes(read(checked.common.MODEL)):
        block = 256 if name == "native" else 2048
        expected.extend(dict(group=name, start=i, stop=min(i+block, count), count=count,
                             states=len(points), native_replacements_excluded=name == "native")
                        for i in range(0, count, block))
    require(saved["independent_spectral_blocks"] == expected, "Incomplete spectral sum")
    control = saved["physical_batch_controls"]
    with np.load(verify(control["measurements"])) as z:
        require(control["passed"] and len(control["rows"]) == 4 and np.array_equal(z["parameters"], points[0])
                and np.array_equal(z["temperature_K"], center["temperature_K"]), "Changed batch controls")
        for r in control["rows"]:
            for field in ("upward", "downward", "incident", "net"):
                name = r["group"] + "_" + field
                np.testing.assert_allclose(z[name + "_reference"], z[name + "_batched"], rtol=1.e-10, atol=1.e-6)
    with np.load(verify(saved["independent_measurements"])) as z:
        require(z["fluxes"].shape == (len(points), 4, len(a.x)), "Changed flux dimensions")
        result = assess(a, saved, z["fluxes"])
    require(saved["comparison"] == result, "Unreproducible response")
    return dict(evidence_audit_passed=True, inputs=[pin(path), *map(pin, FILES)],
                root_verified=result["passed"], comparison=result, branch=a.branch)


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
        execute(args, SCHEMA, run, [*FILES, args.request])
    elif args.mode == "spectrum":
        execute(args, dense.SPECTRUM_SCHEMA, dense.run_spectrum, FILES)
    else:
        if args.mode == "controls":
            result = controls(args.requests, args.references)
        elif args.mode == "audit-root":
            result = audit_root(args.source)
        else:
            result = dense.audit_spectrum(args.source)
        with args.output.open("x") as stream:
            print(json.dumps(dict(result, status="complete", hmc_ready=False), indent=2, allow_nan=False), file=stream)
