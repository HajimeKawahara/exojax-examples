"""Vary the irradiation and retain every physical equation near A C482."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np

import measure_rce_p8_transition_2026_12_15 as dense
from _rce_wasp18b_p8_check import execute
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify


checked = dense.checked
turn = dense.load(ROOT / "tools/rce/turn.py", "rce_turn")
A = ROOT / "results/rce_p8_corrected_recovery_2026-12-06_v5_a_c482.json"
FILES = [*dense.FILES, dense.__file__, __file__, turn.__file__, A, A.with_name(A.stem + "_audit.json"),
         A.with_name(A.stem + "_matrix2.npz")]
SCHEMA = "exojax.p8-local-turn/1"
NODE, CENTER, WIDTH, PROBE = 169, 2311.68, 7., .002


def system():
    # B supplies only the validated bindings, grid and physics replay.
    a = checked.anchor("b")
    failed, audit = read(A), read(FILES[-2])
    archive = read(checked.ARCHIVE)["archive"]
    require(all(pin(f)["sha256"] == archive[str(f.relative_to(ROOT))] for f in FILES[-3:])
            and audit["evidence_audit_passed"] and audit["trajectory_replayed"]
            and not audit["equilibrium_verified"] and pin(A) in audit["inputs"], "Invalid A reference")
    for key in ("variant_case", "pressure_nodes_bar", "fixed_parameters", "model_fingerprint",
                "internal_flux_cgs", "temperature_range_K", "opacity_correction", "physical_binding"):
        require(failed[key] == a.saved[key], "Different C482 controls")
    matrix = failed["matrices"][-1]
    require(matrix["measurements"] == pin(FILES[-1]) and all(v["passed"] for v in matrix["jvp_checks"]),
            "Missing A matrix checks")
    state = failed["final_accepted_state"]
    x, q = (np.asarray(state[k]) for k in ("log_temperature", "quantities"))
    n = len(x)
    with np.load(verify(matrix["measurements"])) as z:
        require(n == 483 and abs(np.exp(z["log_temperature"][NODE])-CENTER) < .5
                and np.array_equal(np.exp(x), state["temperature_K"])
                and not state["strict_candidate"], "Invalid continuation reference")
        jac = z["jacobian"]
    mask = -q[n:]/1.e-8 < -q[1:n]/.1
    return a, (x, q, a.p, mask), jac


def trace(seed, jac, evaluate, accept, report, checkpoint):
    x0, q0, p0, mask = seed
    shifted = p0.copy()
    shifted[-1] += PROBE
    ref, probe = evaluate(x0, p0), evaluate(x0, shifted)
    require(np.max(abs(q0-ref)) < .001 and np.max(abs(ref[len(x0):]-probe[len(x0):])) < 1.e-10,
            "Baseline or entropy changed")
    forcing = (probe-ref)/np.expm1(shifted[-1]-p0[-1])
    report.update(reference=ref.tolist(), irradiation_probe=probe.tolist(), points=[])
    checkpoint("measured_irradiation")
    states = []

    def checked_evaluate(x, p):
        require(np.array_equal(p[:-1], p0[:-1]) and abs(p[-1]-p0[-1]) < .002
                and np.max(abs(np.exp(x)-np.exp(x0))) < 12., "Outside the local diagnostic")
        q = evaluate(x, p)
        require(q.shape == q0.shape and np.isfinite(q).all(), "Invalid column evaluation")
        return q

    for i, t in enumerate((CENTER-WIDTH, CENTER, CENTER+WIDTH, CENTER-WIDTH/2, CENTER+WIDTH/2, None)):
        if t is None:
            if states[1][2][-1] <= max(states[j][2][-1] for j in (0, 2)):
                break
            start, target, matrix = turn.partner(states[:3], jac, forcing, NODE)
        else:
            start, target, matrix = (x0, ref, p0, mask), p0, jac
        row = dict(index=i, constraint_K=t, path=[])
        report["points"].append(row)

        def record(entry):
            row["path"].append(entry)
            checkpoint(f"solve_{i}_{len(row['path'])}_{entry['error_K']:.4g}")

        state = turn.correct(start, target, matrix, forcing, NODE, t, dense.branch.active_step,
                             checked_evaluate, accept, record)
        states.append(state)
        x, _, p, active = state
        row.update(parameters=p.tolist(), temperature_K=np.exp(x).tolist(), mask=active.tolist())


def controls():
    """Use only the archived local quadratic for a solver control."""
    a, seed, jac = system()
    x0, q0, p0, _ = seed
    n = len(x0)
    t0 = np.exp(x0[NODE])
    with np.load(FILES[-1]) as z:
        tstar = np.exp(z["log_temperature"][NODE])

    def evaluate(x, p):
        q = q0 + jac @ (x-x0) + a.forcing[:, -1] * np.expm1(p[-1]-p0[-1])
        q[NODE] -= 2.35*((np.exp(x[NODE])-tstar)**2 - (t0-tstar)**2)
        return q

    def accept(x, q, mask):
        return (abs(q[0]) < .005 and np.all(abs(q[1:n][~mask]) < .005)
                and np.all(abs(q[n:][mask]) < 5.e-10) and np.all(q[1:n][mask] < -.1)
                and np.all(q[n:][~mask] < -1.e-8))

    report = {}
    trace(seed, jac, evaluate, accept, report, lambda _: None)
    rows = report["points"]
    require(len(rows) == 6 and rows[5]["parameters"] in (rows[0]["parameters"], rows[2]["parameters"])
            and all(r["parameters"][-1] < p0[-1] for r in rows), "Failed quadratic control")
    return dict(controls_passed=True, inputs=checked.setup.unique_inputs(list(map(pin, FILES))),
                scope="Quadratic solver control only. No physical root inferred.",
                temperatures_K=[r["temperature_K"][NODE] for r in rows],
                log_shifts=[r["parameters"][-1]-p0[-1] for r in rows],
                corrections=[len(r["path"]) for r in rows])


def certify(phys, args, report):
    import jax
    import jax.numpy as jnp
    from rce_wasp18b_validation import serializable

    center = report["points"][0]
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
        t0, jnp.asarray(center["parameters"]), args, report, phys.checkpoint)
    fluxes = dense.protocol.independent_fluxes(phys.column, phys.context, phys.views, phys.physics,
                                               report["points"], phys.checkpoint, report)
    report["independent_measurements"] = dense.arrays(args, "_flux", fluxes=fluxes)
    return fluxes


def physical_audit(a, saved, files):
    physics = checked.common.corrected.load_physics()
    engine = physics.engine
    dense.verify_sources(saved, physics)
    engine.contexts_restored(saved)
    physics.worker.lifetime.validate_record(saved["matrix_buffer_lifetime"], control=physics.worker.CONTROL)
    physics.stellar.batching.validate_record(saved["stellar_spectral_batch"],
        control=physics.setup["stellar_batch_execution"]["control"]["path"], band_batch=512)
    checked.common.corrected.bounded_thermal.validate(saved[checked.common.corrected.bounded_thermal.FIELD])
    require(all(pin(f) in saved["inputs"] for f in files)
            and saved["source_profile"] == a.descriptor["source"] and saved["source_profile_audit"] == a.descriptor["audit"]
            and saved["model_fingerprint"] == a.saved["model_fingerprint"]
            and saved["variant_case"] == a.saved["variant_case"] and saved["opacity_correction"] == read(checked.common.MODEL)
            and saved["anchor_replay_error"] < .001 and saved["internal_flux_cgs"] == a.saved["internal_flux_cgs"]
            and all(p in saved["inputs"] for p in a.inputs), "Changed C482 physics")
    for key in ("physical_binding", "native_physical_binding", "evaluation"):
        require(saved[key]["tables"] == a.saved["physical_binding"]["tables"]
                and len(saved[key]["tables"]) == 32, "Changed physical operand")
    for key, value in a.saved["provenance"].items():
        other = saved["provenance"][key]
        if key == "execution_adapter":
            require(all(other[k] == v for k, v in value.items() if k != "bindings"), "Changed adapter")
        else:
            require(other == value, "Changed physical runtime")
    points = saved["points"]
    for row in points:
        t, mask = np.asarray(row["temperature_K"]), np.asarray(row["mask"])
        q = np.asarray(row["path"][-1]["q"])
        native = row["native_state"]
        require(engine.finalizer.native_criteria(native, t, mask, saved["internal_flux_cgs"])
                == row["native_criteria"], "Invalid native equilibrium")
        np.testing.assert_allclose(np.asarray(native["radiative_flux"])-saved["internal_flux_cgs"],
                                   q[:len(t)], rtol=0., atol=.001)
        np.testing.assert_allclose(native["stability_residual"], q[len(t):], rtol=0., atol=1.e-8)
    center = points[0]
    expected = []
    for name, count, _ in checked.common.branch.spectral_sizes(read(checked.common.MODEL)):
        block = 256 if name == "native" else 2048
        expected.extend(dict(group=name, start=i, stop=min(i+block, count), count=count,
                             states=len(points), native_replacements_excluded=name == "native")
                        for i in range(0, count, block))
    require(saved["independent_spectral_blocks"] == expected, "Incomplete spectral sum")
    control = saved["physical_batch_controls"]
    with np.load(verify(control["measurements"])) as z:
        require(control["passed"] and len(control["rows"]) == 4 and np.array_equal(z["parameters"], center["parameters"])
                and np.array_equal(z["temperature_K"], center["temperature_K"]), "Changed batch controls")
        for r in control["rows"]:
            for field in ("upward", "downward", "incident", "net"):
                name = r["group"] + "_" + field
                np.testing.assert_allclose(z[name + "_reference"], z[name + "_batched"], rtol=1.e-10, atol=1.e-6)
    with np.load(verify(saved["independent_measurements"])) as z:
        require(z["fluxes"].shape == (len(points), 4, len(a.x)), "Changed flux dimensions")
        return engine, z["fluxes"]


def flux_errors(report, fluxes):
    errors = []
    for row, flux in zip(report["points"], fluxes, strict=True):
        state = row["native_state"]
        require(np.max(abs(flux[3]-state["radiative_flux"])) < .001, "Disjoint flux sum changed")
        errors.append(float(np.max(abs(flux[3]+state["convective_flux"]-report["internal_flux_cgs"]))))
    return errors


def comparison(seed, report, fluxes):
    rows = report["points"]
    t = np.array([r["temperature_K"][NODE] for r in rows])
    dp = np.array([r["parameters"][-1] - seed[2][-1] for r in rows])
    errors = flux_errors(report, fluxes)
    branch = 0 if dp[0] > dp[2] else 2
    shared = (len(rows) == 6 and rows[5]["parameters"] == rows[branch]["parameters"]
              and (t[5]-CENTER)*(t[branch]-CENTER) < 0)
    same = all(row["mask"] == rows[0]["mask"] for row in rows)
    # An interpolating quadratic is a diagnostic, with no extrapolation.
    extrema = []
    for ids in ([0, 1, 2], [3, 1, 4]):
        c, b, a = np.polynomial.polynomial.polyfit(t[ids]-CENTER, dp[ids], 2)
        vertex = -b/(2*a) if a < 0 else None
        inside = vertex is not None and t[ids[0]] < CENTER+vertex < t[ids[2]]
        extrema.append(dict(width_K=float(t[ids[2]]-CENTER), curvature=float(2*a),
                            temperature_K=float(CENTER+vertex) if inside else None,
                            log_shift=float(c+b*vertex+a*vertex**2) if inside else None))
    below = all(e["log_shift"] is not None and e["log_shift"] < 0. for e in extrema)
    return dict(temperature_K=t.tolist(), log_shifts=dp.tolist(), relative_change=np.expm1(dp).tolist(),
                independent_flux_errors_cgs=errors, pairs=[branch, 5] if shared else [],
                roots_verified=bool(max(errors) <= .1),
                same_local_mask=same, sample_peak_below_original=bool(shared and dp.max() < 0 and below),
                quadratic_extrema=extrema,
                changed_interfaces=(np.flatnonzero(np.asarray(rows[0]["mask"]) != seed[-1])+1).tolist(),
                original_point_verified=False, global_endpoint_verified=False)


def accepted(engine, seed, a):
    def check(x, q, mask):
        test = engine.state_metrics(x, q, np.exp(seed[0]), a.saved["temperature_range_K"])
        return test["strict_candidate"] and np.array_equal(engine.candidate_mask(q), mask)
    return check


def run(args, report, save):
    require(args.branch == "a", "Only the archived A trajectory is used")
    a, seed, jac = system()
    with checked.prepared(a, args, report, save) as phys:
        report.update(branch="a", grid_reference="b", seed=pin(A), fixed_parameters=a.p.tolist(),
            model_fingerprint_role="C482 parent. Each state has its own log irradiation.",
            scope="Local continuation only. A temperature is prescribed and its equation is retained.")
        trace(seed, jac, phys.evaluate, accepted(phys.physics.engine, seed, a), report, phys.checkpoint)
        fluxes = certify(phys, args, report)
        report["comparison"] = comparison(seed, report, fluxes)


def audit(path):
    saved = read(path)
    a, seed, jac = system()
    require(saved["schema_version"] == SCHEMA and saved["branch"] == "a" and saved["grid_reference"] == "b"
            and saved["seed"] == pin(A) and np.array_equal(saved["fixed_parameters"], a.p), "Changed A setup")
    engine, fluxes = physical_audit(a, saved, FILES)
    calls = iter([saved["reference"], saved["irradiation_probe"],
                  *(entry["q"] for row in saved["points"] for entry in row["path"])])
    rebuilt = {}
    trace(seed, jac, lambda x, p: np.asarray(next(calls)), accepted(engine, seed, a), rebuilt, lambda _: None)
    require(next(calls, None) is None, "Extra physical evaluation")
    for r, row in zip(rebuilt["points"], saved["points"], strict=True):
        require(all(row[k] == v for k, v in r.items()), "Altered continuation history")
    result = comparison(seed, saved, fluxes)
    require(saved["comparison"] == result, "Altered comparison")
    return dict(evidence_audit_passed=True, inputs=[pin(path), *map(pin, FILES)],
                root_verified=result["roots_verified"], comparison=result, branch="a")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("controls", "run", "audit"), required=True)
    parser.add_argument("--branch", choices=("a",))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--max-seconds", type=float, default=7200)
    args = parser.parse_args()
    if args.mode == "run":
        execute(args, SCHEMA, run, FILES)
    else:
        result = controls() if args.mode == "controls" else audit(args.source)
        with args.output.open("x") as stream:
            json.dump(dict(result, status="complete", hmc_ready=False), stream, indent=2, allow_nan=False)
            stream.write("\n")
