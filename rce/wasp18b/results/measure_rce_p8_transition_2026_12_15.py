"""Real RCE responses at the exact positions requested by the P8 synthetic tree."""

import argparse
import ctypes
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import _rce_p8_checked_column_2026_12_15 as checked
import _rce_p8_joint_jvp_2026_12_04 as joint
import check_rce_p8_thermal_2026_12_15 as energy
from _rce_wasp18b_p8_check import execute
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify


load = checked.setup.profiles.load
branch = load(ROOT / "tools/rce/branch.py", "p8_active")
spectral = load(ROOT / "results/diagnose_rce_p8_corrected_spectra_2026-12-06.py", "checked_spectral")
protocol = spectral.gradient
FILES = [*energy.FILES, __file__, branch.__file__, spectral.__file__, protocol.__file__,
         protocol.previous.__file__, protocol.prior_audit.__file__, joint.__file__,
         spectral.spectra.__file__, spectral.model.__file__, checked.ARCHIVE]
ROOT_SCHEMA = "exojax.p8-transition-root/1"
SPECTRUM_SCHEMA = "exojax.p8-transition-spectrum/1"
STEPS = (2.e-5, 1.e-5)


def design(a, path):
    request = read(path)
    for item in request["inputs"]:
        verify(item)
    require(request["status"] == "pending" and request["branch"] == a.branch
            and request["model_sha256"] == a.saved["model_fingerprint"]["sha256"]
            and pin(checked.ARCHIVE) in request["inputs"]
            and np.array_equal(request["initial_parameters"], a.p)
            and request["step"] == len(request["visited"]) and not request["hmc_ready"],
            "Missing physical request or changed branch")
    p = np.asarray(request["requested"])
    require(p.shape == (3,) and np.all(p >= a.config["prior_lower"]) and np.all(p <= a.config["prior_upper"])
            and np.linalg.norm(p-a.p) > 0, "Out-of-domain request")
    d = (p-a.p)/np.linalg.norm(p-a.p)
    shift = .25 * min(r["maximum_temperature_difference_K"]
                      for r in read(checked.common.SUMMARY)["same_grid_comparisons"])
    points = [p] + [p + sign * h * d for h in STEPS for sign in (-1, 1)]
    return points, d, shift


def controls(requests):
    cases = []
    for path in requests:
        a = checked.anchor(read(path)["branch"])
        points, d, bound = design(a, path)
        for p in points:
            x, mask = branch.predict(a, p)
            linear = a.q + a.forcing @ (p-a.p) + a.jac @ (x-a.x)
            res = joint.equation_rows(linear, mask)
            n = len(x)
            require(np.max(abs(res)) < 1.e-7 and np.max(abs(np.exp(x)-a.t)) < bound
                    and np.all(linear[1:n][mask] < 0.) and np.all(linear[n:][~mask] < 0.),
                    "Invalid affine predictor")
            cases.append(dict(branch=a.branch, parameters=p.tolist(),
                predicted_switches=(np.flatnonzero(mask != a.mask)+1).tolist(),
                predicted_shift_K=float(np.max(abs(np.exp(x)-a.t)))))
    return dict(controls_passed=True, controls="Affine complementarity, domains, requested positions and input pins",
                physical_gpu_calls=0, steps=STEPS, predictions=cases,
                inputs=checked.setup.unique_inputs([*map(pin, FILES), *map(pin, requests)]))


def arrays(args, name, **values):
    path = args.output.with_name(args.output.stem + name + ".npz")
    with path.open("xb") as stream:
        np.savez_compressed(stream, **values)
    return pin(path)


def solve(a, phys, p, shift, row):
    engine = phys.physics.engine
    domain = phys.column.temperature_range

    def accepted(x, q, mask):
        return (np.array_equal(engine.candidate_mask(q), mask)
                and engine.state_metrics(x, q, a.t, domain)["strict_candidate"])

    row.update(parameters=p.tolist(), path=[])
    for entry in branch.correction_path(a, p, phys.evaluate, accepted, shift):
        row["path"].append(entry)
        phys.checkpoint(f"solve_{row['index']}_{len(row['path'])}_{entry['error_K']:.4g}")
    require(entry["converged"], "Physical state failed to converge")
    row.update(temperature_K=np.exp(entry["x"]).tolist(), mask=entry["mask"])


def response(a, phys, p, point, args, report):
    """Measure a fresh matrix and parameter forcing, with four independent JVPs."""
    import jax

    engine = phys.physics.engine
    thermal, split = engine.thermal, engine.split
    x, q = (np.asarray(point["path"][-1][k]) for k in ("x", "q"))
    mask = np.asarray(point["mask"])
    n = len(x)
    fixed_checks = []
    for direction in np.eye(3):
        fixed_checks.append([phys.evaluate(x, p + sign * 1.e-5 * direction) for sign in (-1, 1)])
        phys.checkpoint("parameter_differences_" + str(len(fixed_checks)))
    gc.collect()
    jax.clear_caches()
    matrix_fn, directional = split.prepare(phys.column, phys.context, p, phys.views,
        thermal.factored.prepare_local_jacobian, thermal.directional.prepare)
    start = perf_counter()
    actual, matrix, locality = matrix_fn(x, check_locality=True)
    require(matrix.shape == (2*n-1, n) and np.isfinite(matrix).all()
            and np.max(abs(actual-q)) < .001, "Fresh matrix primal mismatch")
    report.update(temperature_matrix=arrays(args, "_matrix", log_temperature=x, parameters=p, quantities=q,
                  matrix_quantities=actual, jacobian=matrix), locality=locality,
                  matrix_seconds=perf_counter()-start, temperature_jvp_checks=[])
    phys.checkpoint("physical_matrix_saved")
    for index, direction in enumerate(engine.gate.checker.directions(x)):
        primal, tangent, valid = directional(x, direction)
        test = engine.gate.checker.directional_metrics(actual, matrix, primal, tangent, direction, valid)
        require(test["passed"], "Full column JVP disagrees with matrix")
        record = arrays(args, "_jvp" + str(index), direction=direction, quantities=primal, tangent=tangent)
        report["temperature_jvp_checks"].append(dict(test, measurements=record))
        phys.checkpoint("temperature_jvp_" + str(index))
    del matrix_fn, directional
    gc.collect()
    jax.clear_caches()
    action = joint.prepare_split(phys.column, phys.context, phys.views, split)
    forcing = []
    report["parameter_jvp_checks"] = []
    for i, dp in enumerate(np.eye(3)):
        primal, tangent, valid = action(np.r_[x, p], np.r_[np.zeros(n), dp])
        require(valid and np.max(abs(primal-actual)) < .001, "Parameter JVP changed the primal")
        minus, plus = fixed_checks[i]
        error = np.max(abs((plus-minus)/2.e-5-tangent)/(1.e-4 + 1.e-4*abs(tangent)))
        report["parameter_jvp_checks"].append(float(error))
        forcing.append(tangent)
        phys.checkpoint("parameter_jvp_" + str(i))
    forcing = np.stack(forcing, axis=1)
    residual, u = joint.equation_rows(q, mask, matrix)
    _, b = joint.equation_rows(q, mask, forcing)
    dx = np.linalg.solve(u, -b)
    dt = np.exp(x)[:, None]*dx
    defect = np.max(abs(u@dx+b), axis=0)/(1.e-10+1.e-8*np.max(abs(b), axis=0))
    report.update(implicit_linear_error=defect.tolist(), condition=float(np.linalg.cond(u)),
        temperature_error_K=float(np.max(abs(np.exp(x)*np.linalg.solve(u, -residual)))),
        measurements=arrays(args, "_response", forcing=forcing, fixed_checks=fixed_checks, mask=mask,
                            temperature_response=dt, log_temperature_response=dx, a=u, b=b))
    require(np.max(defect) <= 1. and np.all(np.isfinite(dt)), "Implicit solve failed")
    report["thermal"] = linear_energy(a, x, mask, matrix)
    phys.checkpoint("fresh_response_complete")


def linear_energy(a, x, mask, matrix):
    r = energy.stability.reduce_energy(matrix, x, a.saved["pressure_nodes_bar"],
        a.saved["variant_case"]["pressure_boundaries_bar"], a.config["column"]["settings"]["gravity_cgs"],
        1.e4, mask)
    return energy.thermal.modes(r, np.exp(x), mask)[0]


def run(args, report, save):
    import jax
    import jax.numpy as jnp
    from rce_wasp18b_validation import serializable

    a = checked.anchor(args.branch)
    points, d, shift = design(a, args.request)
    report.update(request=pin(args.request), direction=d.tolist(), shift_guard_K=shift, points=[],
                  model_fingerprint_role="Parent atmosphere at the original anchor. Exact positions are stored per point.")
    with checked.prepared(a, args, report, save) as phys:
        require(np.array_equal(phys.column.temperature_range, a.saved["temperature_range_K"]), "Changed domain")
        report.update(anchor_parameters=a.p.tolist(), fixed_parameters=points[0].tolist())
        for i, p in enumerate(points):
            row = dict(index=i)
            report["points"].append(row)
            solve(a, phys, p, shift, row)
        target = report["points"][0]
        report["changed_interfaces"] = (np.flatnonzero(a.mask != target["mask"])+1).tolist()
        response(a, phys, points[0], target, args, report)
        gc.collect()
        jax.clear_caches()
        engine = phys.physics.engine
        t0 = np.asarray(target["temperature_K"])
        native_solver, _, evaluation = engine.finalizer.bind_native(phys.column, phys.context,
                                                                     t0, np.asarray(target["mask"]))
        report["native_physical_binding"] = engine.checked_binding(evaluation, phys.column, phys.views)
        for row in report["points"]:
            t, p, mask = (jnp.asarray(row[k]) for k in ("temperature_K", "parameters", "mask"))
            native = jax.block_until_ready(native_solver(p, (t[:-1], t[-1], mask)))
            state = serializable(native._asdict())
            criteria = engine.finalizer.native_criteria(state, np.asarray(t), np.asarray(mask), phys.column.internal_flux)
            row.update(native_state=state, native_criteria=criteria)
            phys.checkpoint("native_" + str(row["index"]))
        del native_solver, evaluation
        gc.collect()
        jax.clear_caches()
        phys.physics.frozen.physical_controls(phys.column, phys.context, phys.views, engine.split, t0,
            jnp.asarray(points[0]), args, report, phys.checkpoint)
        fluxes = protocol.independent_fluxes(phys.column, phys.context, phys.views, phys.physics, report["points"],
                                             phys.checkpoint, report)
        report["independent_measurements"] = arrays(args, "_flux", fluxes=fluxes)
        report["comparison"] = root_metrics(a, report, fluxes)


def root_metrics(a, saved, fluxes):
    points = saved["points"]
    mask = points[0]["mask"]
    with np.load(verify(saved["measurements"])) as data:
        expected = data["temperature_response"] @ np.asarray(saved["direction"])
    total_errors, differences = [], []
    for row, flux in zip(points, fluxes, strict=True):
        state = row["native_state"]
        total_errors.append(float(np.max(abs(flux[3]+state["convective_flux"]-saved["internal_flux_cgs"]))))
        require(np.max(abs(flux[3]-state["radiative_flux"])) < .001, "Disjoint flux sum changed")
    for i, h in enumerate(STEPS):
        lo, hi = points[1+2*i:3+2*i]
        diff = (np.asarray(hi["temperature_K"])-lo["temperature_K"])/(2*h)
        differences.append(float(np.max(abs(diff-expected)/(.005+.005*abs(expected)))))
    same = all(p["mask"] == mask for p in points)
    passed = (same and max(total_errors) <= .1 and max(differences) <= 1.
              and max(saved["parameter_jvp_checks"]) <= 1. and saved["temperature_error_K"] <= 2.e-8
              and saved["thermal"]["slowest_rate_per_s"] < 0)
    return dict(passed=bool(passed), same_local_mask=same, independent_flux_errors_cgs=total_errors,
                temperature_difference_errors=differences,
                minimum_margin=min(p["native_criteria"]["minimum_complementarity_margin"] for p in points))


def verify_sources(saved, physics):
    require(saved["status"] == saved["stage"] == "complete" and saved["contexts_restored"]
            and saved["finished_utc"] and not saved["hmc_ready"] and all(pin(f) in saved["inputs"] for f in FILES),
            "Missing source identity or closure")
    with physics.engine.stream.memory.configured({}):
        for item in saved["inputs"]:
            verify(item)


def audit_root(path):
    saved = read(path)
    a = checked.anchor(saved["branch"])
    points, direction, shift = design(a, verify(saved["request"]))
    def identity(report):
        # Runtime bindings also list the probe functions called during this run.
        source = report["provenance"]
        return dict(source, execution_adapter={k: v for k, v in source["execution_adapter"].items()
                                              if k != "bindings"})

    require(saved["schema_version"] == ROOT_SCHEMA and saved["source_profile"] == a.descriptor["source"]
            and saved["source_profile_audit"] == a.descriptor["audit"]
            and saved["model_fingerprint"] == a.saved["model_fingerprint"]
            and saved["variant_case"] == a.saved["variant_case"]
            and saved["opacity_correction"] == read(checked.common.MODEL)
            and identity(saved) == identity(a.saved)
            and saved["physical_binding"]["tables"] == saved["evaluation"]["tables"]
            == saved["native_physical_binding"]["tables"] == a.saved["physical_binding"]["tables"]
            and len(saved["evaluation"]["tables"]) == 32
            and np.array_equal(points[0], saved["fixed_parameters"]) and np.array_equal(direction, saved["direction"])
            and saved["anchor_replay_error"] < .001 and saved["shift_guard_K"] == shift
            and all(p in saved["inputs"] for p in a.inputs), "Root design changed")
    physics = checked.common.corrected.load_physics()
    verify_sources(saved, physics)
    engine = physics.engine
    engine.contexts_restored(saved)
    physics.worker.lifetime.validate_record(saved["matrix_buffer_lifetime"], control=physics.worker.CONTROL)
    physics.stellar.batching.validate_record(saved["stellar_spectral_batch"],
        control=physics.setup["stellar_batch_execution"]["control"]["path"], band_batch=512)
    checked.common.corrected.bounded_thermal.validate(saved[checked.common.corrected.bounded_thermal.FIELD])
    for p, row in zip(points, saved["points"], strict=True):
        require(np.array_equal(p, row["parameters"]), "Changed probe point")
        x, active = branch.predict(a, p)
        for i, entry in enumerate(row["path"]):
            np.testing.assert_allclose(entry["x"], x, rtol=0, atol=1.e-13)
            x, q = np.asarray(entry["x"]), np.asarray(entry["q"])
            delta, active = branch.active_step(q, a.jac, active)
            require(np.array_equal(active, entry["mask"]) and np.max(abs(np.exp(x)-a.t)) < shift,
                    "Branch guard or active set changed")
            test = engine.state_metrics(x, q, a.t, a.saved["temperature_range_K"])
            error = float(np.max(abs(np.exp(x)*delta)))
            ok = test["strict_candidate"] and np.array_equal(active, engine.candidate_mask(q)) and error <= 2.e-8
            require(error == entry["error_K"] and test["domain_valid"] and ok == entry["converged"]
                    and ok == (i == len(row["path"])-1), "Changed correction acceptance")
            x = x + delta
        t = np.exp(row["path"][-1]["x"])
        native = row["native_state"]
        require(np.array_equal(t, row["temperature_K"]) and np.array_equal(active, row["mask"])
                and engine.finalizer.native_criteria(native, t, active, saved["internal_flux_cgs"]) ==
                row["native_criteria"], "Changed zero-update certificate")
        np.testing.assert_allclose(np.asarray(native["radiative_flux"])-saved["internal_flux_cgs"],
                                   q[:len(t)], rtol=0., atol=.001)
        np.testing.assert_allclose(native["stability_residual"], q[len(t):], rtol=0., atol=1.e-8)
    x, q, matrix = protocol.prior_audit.matrix_controls(saved, saved["temperature_matrix"],
                                                        saved["temperature_jvp_checks"], engine)
    center = saved["points"][0]
    mask = np.asarray(center["mask"])
    require(np.array_equal(x, center["path"][-1]["x"]) and np.array_equal(q, center["path"][-1]["q"])
            and saved["changed_interfaces"] == (np.flatnonzero(a.mask != mask)+1).tolist(), "Stale matrix")
    with np.load(verify(saved["measurements"])) as z:
        fixed, forcing = z["fixed_checks"], z["forcing"]
        err = np.max(abs((fixed[:, 1]-fixed[:, 0]).T/2.e-5-forcing)/(1.e-4+1.e-4*abs(forcing)), axis=0)
        residual, u = joint.equation_rows(q, mask, matrix)
        _, b = joint.equation_rows(q, mask, forcing)
        dx = z["log_temperature_response"]
        error = np.max(abs(u@dx+b), axis=0)/(1.e-10+1.e-8*np.max(abs(b), axis=0))
        require(np.array_equal(z["a"], u) and np.array_equal(z["b"], b) and np.array_equal(mask, z["mask"])
                and np.array_equal(err, saved["parameter_jvp_checks"]) and np.array_equal(error, saved["implicit_linear_error"])
                and np.max(error) <= 1. and np.array_equal(np.exp(x)[:, None]*dx, z["temperature_response"])
                and saved["temperature_error_K"] == float(np.max(abs(np.exp(x)*np.linalg.solve(u, -residual)))),
                "Changed root response")
    for k, v in linear_energy(a, x, mask, matrix).items():
        np.testing.assert_allclose(saved["thermal"][k], v, rtol=1.e-7, atol=1.e-12)
    expected = []
    for name, count, _ in checked.common.branch.spectral_sizes(read(checked.common.MODEL)):
        step = 256 if name == "native" else 2048
        expected.extend(dict(group=name, start=i, stop=min(i+step, count), count=count,
                             states=len(points), native_replacements_excluded=name == "native")
                        for i in range(0, count, step))
    require(saved["independent_spectral_blocks"] == expected, "Incomplete flux sum")
    control = saved["physical_batch_controls"]
    with np.load(verify(control["measurements"])) as data:
        require(control["passed"] and len(control["rows"]) == 4
                and np.array_equal(data["parameters"], points[0])
                and np.array_equal(data["temperature_K"], center["temperature_K"]), "Mismatched flux controls")
        for r in control["rows"]:
            for field in ("upward", "downward", "incident", "net"):
                prefix = r["group"] + "_" + field
                np.testing.assert_allclose(data[prefix + "_reference"], data[prefix + "_batched"], rtol=1.e-10, atol=1.e-6)
    with np.load(verify(saved["independent_measurements"])) as z:
        require(z["fluxes"].shape == (len(points), 4, len(x)), "Truncated energy measurements")
        comparison = root_metrics(a, saved, z["fluxes"])
    require(comparison == saved["comparison"], "Changed physical assessment")
    return dict(evidence_audit_passed=True, inputs=[pin(path), *map(pin, FILES)],
                root_verified=comparison["passed"], comparison=comparison, branch=a.branch)


def compare_spectrum(predictions, jac, observed, sigma, injected, direction):
    require(predictions.shape == (1+2*len(STEPS), 121) and jac.shape == (121, 3)
            and np.all(np.isfinite(predictions)) and np.all(np.isfinite(jac)) and np.all(sigma > 0.),
            "Invalid resolved response")
    results = []
    for name, y in (("synthetic", injected), ("candidate_diagnostic", observed)):
        stats = spectral.spectra.gaussian_statistics(predictions[0], y, sigma, jac)
        expected = jac @ direction
        dll = float(np.asarray(stats["log_likelihood_gradient"]) @ direction)
        pairs = []
        for i, step in enumerate(STEPS):
            minus, plus = predictions[1+2*i:3+2*i]
            fd = (plus-minus)/(2*step)
            relative = np.linalg.norm((fd-expected)/sigma)/max(1., np.linalg.norm(expected/sigma))
            # Evaluate the difference of two squares without subtracting large likelihoods.
            fd_ll = float(np.sum(fd*(y-(plus+minus)/2.)/sigma**2))
            error = float(abs(fd_ll-dll)/(.005+.005*abs(dll)))
            pairs.append(dict(step=step, weighted_relative_error=float(relative), score=dll,
                              finite_difference=fd_ll, normalized_error=error,
                              passed=bool(relative <= .005 and error <= 1.)))
        results.append(dict(data=name, statistics=stats, checks=pairs))
    return results


def run_spectrum(args, report, save):
    import jax
    from rce_wasp18b_validation import variant_column

    start = perf_counter()
    require(jax.default_backend() == "gpu" and jax.config.x64_enabled
            and ctypes.CDLL(None, use_errno=True).prctl(41, 1, 0, 0, 0) == 0, "Bounded GPU spectrum")
    root, audit = read(args.source), read(args.audit)
    require(audit["evidence_audit_passed"] and pin(args.source) in audit["inputs"]
            and audit["branch"] == args.branch == root["branch"], "Unpaired root audit")
    a = checked.anchor(args.branch)
    with np.load(verify(root["measurements"])) as z:
        dt = z["temperature_response"]
    nodes = np.asarray([row["temperature_K"] for row in root["points"]])
    parameters = np.asarray([row["parameters"] for row in root["points"]])
    anchor = ROOT / f"results/rce_p8_corrected_checks_2026-12-06_{args.branch}_spectrum.npz"
    require(pin(anchor) in read(verify(root["request"]))["inputs"], "Missing spectral reference")
    with np.load(anchor) as z:
        injected, observed, sigma = z["prediction"][0], z["observed"], z["sigma"]
    report.update(status="running", request=root["request"], model_fingerprint=a.saved["model_fingerprint"],
                  source_profile=a.descriptor["source"], source_profile_audit=a.descriptor["audit"],
                  root=pin(args.source), root_audit=pin(args.audit), branch=a.branch, hmc_ready=False,
                  direction=root["direction"], changed_interfaces=root["changed_interfaces"],
                  inputs=checked.setup.unique_inputs([*report["inputs"], *spectral.inputs(), *root["inputs"], pin(args.source),
                       pin(args.audit), pin(anchor), root["measurements"]]))

    def checkpoint(index, count):
        report.update(stage="spectrum", chunks_completed=index, chunk_count=count, elapsed_seconds=perf_counter()-start)
        save()
        print(index, count, round(report["elapsed_seconds"], 1), flush=True)
        require(not args.stop_file.exists() and perf_counter()-start < args.max_seconds, "Spectrum timeout")

    physics = checked.common.corrected.load_physics()
    api = spectral.accuracy.spectral
    with (api.memory.configured(report), physics.engine.merged.compatibility(report),
          api.cell_spectra.source.configured(report), api.kernels.prepared(report) as (base, context, accepted)):
        column = variant_column(base, a.saved["variant_case"])
        require(np.array_equal(column.nodes, a.saved["pressure_nodes_bar"])
                and np.array_equal(column.observation.fp_fs, observed)
                and np.array_equal(column.observation.uncertainty, sigma)
                and column.observation.sha256 == read(checked.ARCHIVE)["observation"], "Changed observation")
        with spectral.model.accepted_coefficient_reader(column, report):
            pred, jac, diagnostics = spectral.spectra.branch_spectra(column, np.vstack((nodes, a.t)),
                np.vstack((parameters, a.p)), [dt], [0], on_chunk=checkpoint)
    for k in ("streaming_hash_execution", "cell_source_reconstruction", "diffgrid_compatibility",
              "coefficient_compatibility", "execution_adapter"):
        require(report[k]["restored"], "Spectral context did not close")
    err = float(np.max(abs(pred[-1]-injected)/sigma))
    require(err < 1.e-6 and diagnostics["all_chunk_coefficients_verified"] and diagnostics["chunk_count"] == 84,
            "Anchor spectrum or resolved coefficients changed")
    result = compare_spectrum(pred[:-1], jac[0], observed, sigma, injected, np.asarray(root["direction"]))
    report.update(status="complete", stage="complete", contexts_restored=True, elapsed_seconds=perf_counter()-start,
        diagnostics=diagnostics, comparisons=result, replay_sigma=err,
        measurements=arrays(args, "", parameters=parameters, temperature_K=nodes, temperature_response=dt,
            prediction=pred[:-1], anchor_prediction=pred[-1], spectral_jacobian=jac[0],
            observed=observed, injected=injected, sigma=sigma))


def audit_spectrum(path):
    saved = read(path)
    a = checked.anchor(saved["branch"])
    verify_sources(saved, checked.common.corrected.load_physics())
    source, review = (verify(saved[k]) for k in ("root", "root_audit"))
    root, audit = read(source), read(review)
    require(saved["schema_version"] == SPECTRUM_SCHEMA and saved["request"] == root["request"]
            and saved["model_fingerprint"] == root["model_fingerprint"] == a.saved["model_fingerprint"]
            and saved["source_profile"] == a.descriptor["source"]
            and saved["source_profile_audit"] == a.descriptor["audit"]
            and saved["direction"] == root["direction"] and saved["changed_interfaces"] == root["changed_interfaces"]
            and audit["evidence_audit_passed"] and pin(source) in audit["inputs"]
            and audit["branch"] == root["branch"] == a.branch and audit["comparison"] == root["comparison"]
            and audit["root_verified"] == root["comparison"]["passed"], "Wrong source or response")
    for k in ("streaming_hash_execution", "cell_source_reconstruction", "diffgrid_compatibility",
              "coefficient_compatibility", "execution_adapter"):
        require(saved[k]["restored"], "Unrestored adapter")
    anchor = ROOT / f"results/rce_p8_corrected_checks_2026-12-06_{a.branch}_spectrum.npz"
    require(pin(anchor) in read(verify(root["request"]))["inputs"], "Unpaired spectral reference")
    with (np.load(verify(saved["measurements"])) as data, np.load(anchor) as base,
          np.load(verify(root["measurements"])) as response):
        require(np.array_equal(data["temperature_response"], response["temperature_response"])
                and np.array_equal(data["parameters"], [p["parameters"] for p in root["points"]])
                and np.array_equal(data["temperature_K"], [p["temperature_K"] for p in root["points"]])
                and np.array_equal(data["injected"], base["prediction"][0])
                and np.array_equal(data["sigma"], base["sigma"])
                and np.array_equal(data["observed"], base["observed"]), "Mismatched spectral states or data")
        err = float(np.max(abs(data["anchor_prediction"] - data["injected"]) / data["sigma"]))
        comparisons = compare_spectrum(data["prediction"], data["spectral_jacobian"], data["observed"],
                                       data["sigma"], data["injected"], np.asarray(root["direction"]))
    diagnostics = saved["diagnostics"]
    require(err == saved["replay_sigma"] and err < 1.e-6 and comparisons == saved["comparisons"]
            and saved["chunks_completed"] == saved["chunk_count"] == diagnostics["chunk_count"] == 84
            and diagnostics["resolving_power"] == 700. and diagnostics["all_chunk_coefficients_verified"],
            "Incomplete measurements or altered assessment")
    passed = (audit["root_verified"] and all(c["passed"] for r in comparisons for c in r["checks"])
              and all(v == 0 for row in diagnostics["splitting_clip_counts"] for v in row))
    return dict(evidence_audit_passed=True, physical_response_verified=passed, branch=a.branch,
                comparisons=comparisons, inputs=[pin(path), pin(source), pin(review), *map(pin, FILES)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("controls", "run", "audit-root", "spectrum", "audit-spectrum"),
                        required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--request", type=Path)
    parser.add_argument("--requests", type=Path, nargs="+")
    parser.add_argument("--branch", choices=("a", "b"))
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--max-seconds", type=float, default=21600)
    args = parser.parse_args()
    if args.mode == "run":
        execute(args, ROOT_SCHEMA, run, [*FILES, args.request])
    elif args.mode == "spectrum":
        execute(args, SPECTRUM_SCHEMA, run_spectrum, FILES)
    else:
        if args.mode == "controls":
            result = controls(args.requests)
        else:
            result = audit_root(args.source) if args.mode == "audit-root" else audit_spectrum(args.source)
        with args.output.open("x") as stream:
            json.dump(dict(result, status="complete", hmc_ready=False), stream, indent=2, allow_nan=False)
            stream.write("\n")
