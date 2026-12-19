"""Measure the same three spectral derivatives on the two shared pressure grids."""

import argparse
import ctypes
import gc
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

import measure_rce_p8_krylov_2026_12_15 as joint
import measure_rce_p8_turn_2026_12_15 as physical
from _rce_wasp18b_p8_check import execute
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify


checked, dense = joint.checked, joint.dense
GRID = ROOT / "results/rce_p8_corrected_checks_2026-12-06_grid.json"
FILES = [*joint.FILES, *physical.FILES, __file__, GRID, GRID.with_name(GRID.stem + "_audit.json")]
SCHEMA = "exojax.rce-common-gradient/1"
RESPONSE = "exojax.rce-common-spectrum/1"
DIRECTION = np.array([.4, -.3, .2])


def anchor(branch, layers):
    """Use the certified profile. Only the preconditioner uses an older matrix."""
    study = read(checked.ARCHIVE)
    require(layers in (354, 418) and branch in ("a", "b")
            and pin(checked.ARCHIVE)["sha256"] == checked.REVIEW, "Unknown common profile")
    rows = checked.common.roots()
    descriptor, saved, t = next(r for r in rows if r[0]["branch"] == branch and r[0]["layers"] == layers)
    pos = [r[0] for r in rows].index(descriptor)
    grid = read(GRID)
    for item in (descriptor["source"], descriptor["audit"], pin(GRID), pin(FILES[-1])):
        require(study["archive"][str(verify(item).relative_to(ROOT))] == item["sha256"], "Changed input")
    require(grid["descriptors"][pos] == descriptor and read(FILES[-1])["evidence_audit_passed"]
            and grid["model_fingerprint"] == saved["model_fingerprint"]
            and saved["fixed_parameters"] == study["parameters"] == grid["parameters"]
            and grid["observation_sha256"] == study["observation"] and saved["native_equilibrium_verified"],
            "Unpaired pressure experiment")
    row = saved["matrices"][-1]
    with np.load(verify(row["measurements"])) as z:
        matrix = z["jacobian"]
        require(matrix.shape == (2*len(t)-1, len(t)) and np.array_equal(z["parameters"], grid["parameters"])
                and all(test["passed"] for test in row["jvp_checks"]), "Invalid preconditioner")
    target = dict(read(checked.common.branch.SOURCE), variant_case=saved["variant_case"],
                  pressure_nodes_bar=saved["pressure_nodes_bar"])
    state = saved["native_state"]
    q = np.r_[np.asarray(state["radiative_flux"])-saved["internal_flux_cgs"], state["stability_residual"]]
    inputs = checked.setup.unique_inputs([*checked.common.inputs(), row["measurements"],
                *map(pin, (checked.ARCHIVE, checked.CONFIG, checked.__file__, *FILES))])
    return SimpleNamespace(branch=branch, layers=layers, descriptor=descriptor, saved=saved, target=target,
            t=t, x=np.log(t), p=np.array(grid["parameters"]), q=q, jac=matrix, mask=np.array(state["convective_mask"]),
            config=read(checked.CONFIG)["configuration"], inputs=inputs, prediction=np.array(grid["predictions"][pos]),
            sigma=np.array(grid["uncertainty"]), observed=np.array(grid["observation"]["observed"]))


def request(a):
    return dict(layers=a.layers, branch=a.branch, source=a.descriptor["source"], audit=a.descriptor["audit"],
        reference=pin(GRID), matrix=a.saved["matrices"][-1]["measurements"], parameters=a.p.tolist(),
        direction=DIRECTION.tolist(), nested_steps=list(dense.STEPS), hmc_ready=False)


def load(path):
    item = read(path)
    a = anchor(item["branch"], item["layers"])
    require(item == request(a), "Changed grid request")
    return a


def correct(a, x, p, evaluate, engine, checkpoint, row):
    """Refine each trial independently with a local secant update."""
    row.update(parameters=p.tolist(), path=[])
    m = joint.active(a.q, a.mask, a.jac)
    shift = 0.25*min(r["maximum_temperature_difference_K"]
                     for r in read(checked.common.SUMMARY)["same_grid_comparisons"])
    for i in range(16):
        t = np.exp(x)
        require(np.max(abs(t-a.t)) < shift, "Left local branch")
        q = evaluate(x, p)
        r = joint.joint.equation_rows(q, a.mask)
        if i:
            delta = x-prev
            if delta@delta > 0.:
                m = m + np.outer(r-last-m@delta, delta)/(delta@delta)
        step = np.linalg.solve(m, -r)
        err = float(max(abs(t*step)))
        ok = (err <= 2.e-8 and np.array_equal(engine.candidate_mask(q), a.mask)
              and engine.state_metrics(x, q, a.t, a.saved["temperature_range_K"])["strict_candidate"])
        row["path"].append(dict(x=x.tolist(), q=q.tolist(), error_K=err, converged=bool(ok)))
        checkpoint(f"correct_{row['index']}_{i}_{err:.3g}")
        if ok:
            row.update(temperature_K=t.tolist(), mask=a.mask.tolist())
            return
        prev, last = x, r
        x = x+step
    raise ValueError("Local correction did not reach the original tolerances")


def probes(a, center, response):
    x = np.array(center["path"][-1]["x"])
    with np.load(verify(response)) as z:
        change = z["log_temperature_response"]@DIRECTION
    for h in dense.STEPS:
        for sign in (-1, 1):
            yield x + sign*h*change, a.p + sign*h*DIRECTION


def run(args, report, save):
    import jax

    a = load(args.request)
    require(a.branch == args.branch, "Different branch")
    report.update(points=[dict(index=0)], request=pin(args.request), fixed_parameters=a.p.tolist(),
                  direction=DIRECTION.tolist(), layers=a.layers, changed_interfaces=[])
    with checked.prepared(a, args, report, save) as phys:
        engine = phys.physics.engine
        correct(a, a.x, a.p, phys.evaluate, engine, phys.checkpoint, report["points"][0])
        joint.measure(a, phys, args, report)
        gc.collect()
        jax.clear_caches()
        for i, (x, p) in enumerate(probes(a, report["points"][0], report["measurements"]), 1):
            row = dict(index=i)
            report["points"].append(row)
            correct(a, x, p, phys.evaluate, engine, phys.checkpoint, row)
        fluxes = physical.certify(phys, args, report)
        report["comparison"] = joint.assess(a, report, fluxes)


def audit(path):
    saved = read(path)
    a = load(verify(saved["request"]))
    require(saved["schema_version"] == SCHEMA and saved["branch"] == a.branch
            and saved["layers"] == a.layers and np.array_equal(DIRECTION, saved["direction"])
            and np.array_equal(a.p, saved["fixed_parameters"]) and len(saved["points"]) == 5,
            "Changed response design")
    engine, fluxes = physical.physical_audit(a, saved, FILES)
    center = saved["points"][0]
    for i, (x, p) in enumerate([(a.x, a.p), *probes(a, center, saved["measurements"])]):
        point = saved["points"][i]
        steps = iter(point["path"])
        derived = dict(index=i)
        correct(a, x, p, lambda *_: np.asarray(next(steps)["q"]), engine, lambda _: None, derived)
        require(next(steps, None) is None and all(point[k] == v for k, v in derived.items()),
                "Modified correction path")
    result = joint.assess(a, saved, fluxes)
    require(result == saved["comparison"], "Changed derivative checks")
    return dict(evidence_audit_passed=True, branch=a.branch, comparison=result, root_verified=result["passed"],
                layers=a.layers, inputs=[pin(path), saved["request"], *map(pin, FILES), saved["measurements"]])


def controls(paths):
    rows = []
    inputs = [*map(pin, (*FILES, *paths))]
    for path in paths:
        a = load(path)
        inputs.extend(a.inputs)
        m = joint.active(a.q, a.mask, a.jac)
        # Independent smooth linear model with the archived preconditioner.
        d = np.sin(np.arange(len(a.x))[:, None]*np.arange(1, 4))
        b = -m@d
        dx, history = joint.response.implicit(a.t, m, b, lambda v, k: m@v+b[:, k])
        error = float(np.max(abs(a.t[:, None]*(dx-d))))
        require(error < 1.e-6, "Failed implicit control")
        engine = checked.common.corrected.load_physics().engine
        row = dict(index=0)
        correct(a, a.x, a.p, lambda x, p: a.q+a.jac@(x-a.x), engine, lambda _: None, row)
        shift = float(max(abs(np.array(row["temperature_K"])-a.t)))
        require(shift < .05 and row["mask"] == a.mask.tolist(), "Failed linear correction")
        rows.append(dict(branch=a.branch, layers=a.layers, linear_change_K=shift,
                         estimated_error_K=error, actions=len(history)))
    return dict(controls_passed=True, cases=rows, inputs=checked.setup.unique_inputs(inputs))


def spectrum(args, report, save):
    import jax
    from rce_wasp18b_validation import variant_column

    start = perf_counter()
    require(jax.default_backend() == "gpu" and jax.config.x64_enabled
            and ctypes.CDLL(None, use_errno=True).prctl(41, 1, 0, 0, 0) == 0, "Bounded GPU spectrum")
    root, review = read(args.source), read(args.audit)
    a = load(verify(root["request"]))
    require(a.branch == args.branch == root["branch"] == review["branch"]
            and review["evidence_audit_passed"] and pin(args.source) in review["inputs"]
            and review["comparison"] == root["comparison"], "Unpaired root")
    with np.load(verify(root["measurements"])) as z:
        dt = z["temperature_response"]
    nodes = np.asarray([row["temperature_K"] for row in root["points"]])
    parameters = np.asarray([row["parameters"] for row in root["points"]])
    spectral = dense.spectral
    report.update(status="running", request=root["request"], model_fingerprint=a.saved["model_fingerprint"],
        root=pin(args.source), root_audit=pin(args.audit), branch=a.branch, layers=a.layers, hmc_ready=False,
        inputs=checked.setup.unique_inputs([*report["inputs"], *spectral.inputs(), *root["inputs"],
            pin(args.source), pin(args.audit), root["measurements"], root["request"]]))

    def checkpoint(index, count):
        report.update(stage="spectrum", chunks_completed=index, chunk_count=count, elapsed_seconds=perf_counter()-start)
        save()
        print(index, count, round(report["elapsed_seconds"], 1), flush=True)
        require(not args.stop_file.exists() and perf_counter()-start < args.max_seconds, "Spectrum budget")

    physics = checked.common.corrected.load_physics()
    api = spectral.accuracy.spectral
    with (api.memory.configured(report), physics.engine.merged.compatibility(report),
          api.cell_spectra.source.configured(report), api.kernels.prepared(report) as (base, context, accepted)):
        column = variant_column(base, a.saved["variant_case"])
        require(np.array_equal(column.nodes, a.saved["pressure_nodes_bar"])
                and np.array_equal(column.observation.fp_fs, a.observed)
                and np.array_equal(column.observation.uncertainty, a.sigma)
                and column.observation.sha256 == read(checked.ARCHIVE)["observation"], "Different observation")
        with spectral.model.accepted_coefficient_reader(column, report):
            pred, jac, diagnostics = spectral.spectra.branch_spectra(column, np.vstack((nodes, a.t)),
                np.vstack((parameters, a.p)), [dt], [0], on_chunk=checkpoint)
    err = float(np.max(abs((pred[-1]-a.prediction)/a.sigma)))
    comparisons = dense.compare_spectrum(pred[:-1], jac[0], a.observed, a.sigma, a.prediction, DIRECTION)
    report.update(status="complete", stage="complete", contexts_restored=True, elapsed_seconds=perf_counter()-start,
        diagnostics=diagnostics, comparisons=comparisons, replay_sigma=err,
        measurements=dense.arrays(args, "", parameters=parameters, temperature_K=nodes, temperature_response=dt,
            prediction=pred[:-1], replay=pred[-1], spectral_jacobian=jac[0], observed=a.observed, sigma=a.sigma))


def audit_spectrum(path):
    saved = read(path)
    a = load(verify(saved["request"]))
    dense.verify_sources(saved, checked.common.corrected.load_physics())
    source, proof = (verify(saved[k]) for k in ("root", "root_audit"))
    root, review = read(source), read(proof)
    require(saved["schema_version"] == RESPONSE and saved["request"] == root["request"]
            and saved["model_fingerprint"] == root["model_fingerprint"] == a.saved["model_fingerprint"]
            and saved["layers"] == root["layers"] == review["layers"] == a.layers
            and saved["branch"] == root["branch"] == review["branch"] == a.branch
            and review["evidence_audit_passed"] and pin(source) in review["inputs"]
            and review["comparison"] == root["comparison"] and all(pin(f) in saved["inputs"] for f in FILES)
            and review["root_verified"] == root["comparison"]["passed"], "Unpaired pressure response")
    for key in ("streaming_hash_execution", "cell_source_reconstruction", "diffgrid_compatibility",
                "coefficient_compatibility", "execution_adapter"):
        require(saved[key]["restored"], "Unrestored adapter")
    with np.load(verify(saved["measurements"])) as data, np.load(verify(root["measurements"])) as measured:
        require(np.array_equal(data["temperature_response"], measured["temperature_response"])
                and np.array_equal(data["parameters"], [p["parameters"] for p in root["points"]])
                and np.array_equal(data["temperature_K"], [p["temperature_K"] for p in root["points"]])
                and np.array_equal(data["sigma"], a.sigma) and np.array_equal(data["observed"], a.observed),
                "Changed spectrum or state")
        err = float(np.max(abs((data["replay"]-a.prediction)/a.sigma)))
        comparisons = dense.compare_spectrum(data["prediction"], data["spectral_jacobian"],
                                             a.observed, a.sigma, a.prediction, DIRECTION)
    d = saved["diagnostics"]
    require(err == saved["replay_sigma"] and err < 1.e-6 and comparisons == saved["comparisons"]
            and saved["chunks_completed"] == saved["chunk_count"] == d["chunk_count"] == 84
            and d["resolving_power"] == 700. and d["all_chunk_coefficients_verified"], "Incomplete spectrum")
    passed = (review["root_verified"] and all(c["passed"] for r in comparisons for c in r["checks"])
              and not np.any(d["splitting_clip_counts"]))
    return dict(evidence_audit_passed=True, physical_response_verified=bool(passed), branch=a.branch,
        layers=a.layers, comparisons=comparisons, inputs=[pin(path), pin(source), pin(proof), saved["measurements"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("request", "controls", "run", "audit-root", "spectrum", "audit-spectrum"),
                        required=True)
    parser.add_argument("--branch", choices=("a", "b"))
    parser.add_argument("--layers", type=int, choices=(354, 418))
    parser.add_argument("--request", type=Path)
    parser.add_argument("--requests", nargs="+", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--max-seconds", type=float, default=10800)
    args = parser.parse_args()
    if args.mode == "run":
        execute(args, SCHEMA, run, FILES)
    elif args.mode == "spectrum":
        execute(args, RESPONSE, spectrum, FILES)
    else:
        if args.mode == "request":
            result = request(anchor(args.branch, args.layers))
        elif args.mode == "controls":
            result = controls(args.requests)
        else:
            result = dict((audit if args.mode == "audit-root" else audit_spectrum)(args.source),
                          status="complete", hmc_ready=False)
        with args.output.open("x") as stream:
            print(json.dumps(result, indent=2, allow_nan=False), file=stream)
