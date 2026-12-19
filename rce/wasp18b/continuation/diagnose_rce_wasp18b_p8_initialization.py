"""Inspect saved P7 failures or run a controlled initial-mask experiment.

The default mode reads saved states only. With --run, reproduce the nominal
control, then retry only the seven failed points with the same temperatures
and an initially empty convective mask. Active-mask updates remain enabled.
Use --check-inputs for CPU asset loading or --control-only for the GPU control.
No spectra, prior changes, solver repairs, or opacity extensions are made.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ACCEPTANCE = ROOT / "results/rce_wasp18b_p7_acceptance.json"
SAVED = ROOT / "results/rce_wasp18b_final8_prior_diagnostic.json"
P7_READERS = {
    # Serialization readers are unchanged from P7's 2d14ad0c baseline;
    # the streaming reader is unchanged from its submitted 751ab343 source.
    "src/exojax/opacity/io/serialization.py": "22015b7ca3fd7b957ab21f805050cbe7a57d13125bcba8aa7dd4acc96cbae972",
    "src/exojax/opacity/diffgrid/io.py": "7d8a4ff02a7036a77bf1b0f4c209c259c4fed4f92d01cf805657799f794c5a80",
    "examples/_rce_wasp18b_streaming.py": "be0795b49df81c0c92b0dfe5e69d1a75d52b53edd2c66d8c9be4d39b598f5cbd",
}


def read(path):
    return json.loads(Path(path).read_text())


def pin(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def load_saved():
    acceptance = read(ACCEPTANCE)
    record = next(row for row in acceptance["evidence"] if row["path"] == str(SAVED))
    for entry in (record, acceptance["manifest"], acceptance["baseline"]):
        require(pin(entry["path"])["sha256"] == entry["sha256"],
                f"Accepted input changed: {entry['path']}")
    saved = read(SAVED)
    failed = [row["case"]["name"] for row in saved["runs"] if not row["state"]["converged"]]
    require(failed == acceptance["prior_summary"]["unresolved_cases"] and len(failed) == 7,
            "Expected the accepted seven failed prior points")
    return acceptance, saved


def summarize_stage(stage):
    state = stage["state"]
    temperature = np.append(state["temperature"], state["bottom_temperature"])
    initial = np.append(stage["initial_temperature_K"], stage["initial_bottom_temperature_K"])
    residual = np.asarray(state["scaled_residual"])
    return {
        "index": stage["index"], "status": stage["status_name"],
        "iterations": state["iterations"], "backtracks": state["backtracks"],
        "seconds": stage["seconds"],
        "max_scaled_residual": float(np.max(np.abs(residual))),
        "worst_residual_row": int(np.argmax(np.abs(residual))),
        "minimum_temperature_K": float(np.min(temperature)),
        "coldest_node": int(np.argmin(temperature)),
        "max_temperature_change_K": float(np.max(np.abs(temperature - initial))),
        "convective_connections": np.flatnonzero(state["convective_mask"]).tolist(),
        "next_convective_connections": np.flatnonzero(stage["next_convective_mask"]).tolist(),
        "minimum_convective_flux_cgs": float(np.min(state["convective_flux"])),
        "maximum_stability_residual": float(np.max(state["stability_residual"])),
    }


def analyze(saved):
    rows = []
    for row in saved["runs"]:
        if row["state"]["converged"]:
            continue
        stages = [summarize_stage(stage) for stage in row["stages"]]
        last, reference = stages[-1], stages[min(5, len(stages) - 1)]
        rows.append({
            "case": row["case"], "status": row["status_name"],
            "stop_reason": row["stop_reason"],
            "finite_valid_returned_state": row["finite_valid_returned_state"],
            "lower_temperature_margin_K": last["minimum_temperature_K"] - saved["domains"]["temperature_K"][0],
            "late_residual_reduction_fraction": 1.0 - last["max_scaled_residual"] / reference["max_scaled_residual"],
            "late_reference_stage": reference["index"], "stages": stages,
        })
    converged = [row for row in saved["runs"] if row["state"]["converged"]]
    return {
        "cases": rows,
        "original_failed_solve_hours": sum(stage["seconds"] for row in rows for stage in row["stages"]) / 3600,
        "common_initial_convective_connections": np.flatnonzero(saved["initial_convective_mask"]).tolist(),
        "converged_cases": len(converged),
        "converged_cases_with_empty_mask": sum(not any(row["state"]["convective_mask"]) for row in converged),
        "findings": [
            "Four iteration-budget failures stagnate despite many rejected line-search trials.",
            "Three domain-step failures reach the 1500 K bound and repeat unchanged temperatures with alternating masks.",
            "All 20 successful controls finish with an empty convective mask; the shared initial mask activates connections 13--17.",
        ],
        "hypothesis": "The shared initial mask can steer Newton iteration into an unfavorable path; the mask-only intervention tests this hypothesis.",
        "limitations": [
            "Saved stages do not contain individual Newton matrices, trial vectors, or rejection reasons beyond the solver status.",
            "Stagnation does not distinguish Jacobian conditioning, derivative error, interpolation branches, or a poor basin of attraction.",
            "A domain-step failure does not establish that an equilibrium root lies outside the tables.",
            "The successful radiative cases do not prove that the seven failed cases must be radiative.",
        ],
    }


def prepare_accepted_column(manifest, observation, report):
    """Load the pinned P7 coordinates with their unchanged 1.6 reader contract.

    Only the streaming reader's version comparison is adapted while loading.
    Archive hashes, schemas, shapes, dtypes, and coordinate digests remain
    checked by the original readers. The installed package version is retained.
    """
    import exojax
    import _rce_wasp18b_streaming as streaming
    import rce_wasp18b_forward as forward

    acceptance = read(ACCEPTANCE)
    require(manifest.sha256["__manifest__"] == acceptance["manifest"]["sha256"],
            "Version compatibility is restricted to the accepted P7 manifest")
    for path, digest in P7_READERS.items():
        require(pin(ROOT / path)["sha256"] == digest, f"P7 reader changed: {path}")
    versions = {read(manifest.paths[entry["metadata_asset"]])["exojax_version"]
                for entry in manifest.config["opacity"]["lbl"].values()}
    require(versions == {"1.6"}, "Unexpected version in accepted Diffgrid metadata")
    evidence = dict(saved_version="1.6", runtime_version=exojax.__version__,
                    source_sha256=P7_READERS, metadata_reads=0, restored=False,
                    scope="Pinned P7 streaming coordinates only; strict schema, dtype, and hash checks remain enabled.")
    report["diffgrid_compatibility"] = evidence
    original = streaming._ensure_compatible_versions

    def accepted_version(version):
        require(version == "1.6", f"Unexpected P7 streaming asset version: {version}")
        evidence["metadata_reads"] += 1

    streaming._ensure_compatible_versions = accepted_version
    try:
        return forward.prepare_column(manifest, observation, stream_resolved=True)
    finally:
        streaming._ensure_compatible_versions = original
        evidence["restored"] = True


def run_experiment(acceptance, saved, report, save, *, check_inputs_only=False, control_only=False):
    os.environ.setdefault("JAX_PLATFORMS", "cpu" if check_inputs_only else "cuda")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    sys.path[:0] = [str(ROOT / "examples"), str(ROOT / "src"), str(ROOT / "results")]
    import jax
    import jax.numpy as jnp
    from _rce_observation import load_emission_candidate
    from _rce_wasp18b_assets import load_manifest
    from _rce_wasp18b_continuation import PreparedMaskContinuation
    from exojax.atm.rce_device import RceStatus
    import rce_wasp18b_forward as forward
    from rce_wasp18b_validation import serializable
    from rce_wasp18b_explicit_ckd import ExplicitCKDContext
    from rce_wasp18b_final8_prior import audit_returned, baseline_checks, column_domains, source_metadata

    jax.config.update("jax_enable_x64", True)
    backend = "cpu" if check_inputs_only else "gpu"
    require(jax.default_backend() == backend, f"This mode requires the {backend} backend")
    context = ExplicitCKDContext()
    try:
        with context:
            runtime = forward.provenance()
            for key in ("jax", "jaxlib", "x64", "exogibbs_code_sha256"):
                require(runtime[key] == acceptance["runtime"][key], f"Runtime changed: {key}")
            report["provenance"] = runtime
            report["historical_runtime"] = acceptance["runtime"]
            manifest = load_manifest(acceptance["manifest"]["path"])
            require(manifest.config == saved["configuration"] and manifest.sha256 == saved["asset_sha256"],
                    "The accepted physical configuration or assets changed")
            plan = read(ROOT / "results/rce_wasp18b_final8_prior_plan.json")
            observation = load_emission_candidate(plan["observation"])
            require(observation.sha256 == saved["observation_sha256"], "Observation changed")
            column = prepare_accepted_column(manifest, observation, report)
            domains = column_domains(column, source_metadata())
            require(domains == saved["domains"], "Loaded physics domains changed")
            report["input_verification"] = dict(
                manifest_files=len(manifest.paths), observation_bins=len(observation.uncertainty),
                species=list(column.ckd), resolved_chunks=len(column.resolved_stream.chunks),
                domains_match=True, resolved_coefficients_loaded=False)
            save()
            if check_inputs_only:
                report.update(status="inputs_verified", summary={"rce_solves": 0})
                return
            nominal = jnp.asarray(manifest.config["parameters"], dtype=float)
            solver = PreparedMaskContinuation(column, nominal)
            require(serializable(solver.solver_options) == saved["solver_options"]
                    and solver.max_stages == saved["maximum_stages"], "Solver options changed")
            original_seed = solver.initial_state
            for actual, key in zip(original_seed, ("initial_temperature_K", "initial_bottom_temperature_K", "initial_convective_mask")):
                require(np.array_equal(actual, saved[key]), f"Initial state changed: {key}")
            entropy_fn = jax.jit(column.entropy)
            depth_fn = context.bind(column.optical_depth, column)
            flux_fn = context.bind(column.fluxes, column)
            report.update(status="running", solve_compile_seconds=solver.compile_seconds,
                          solver_options=serializable(solver.solver_options), maximum_stages=solver.max_stages)
            control = saved["runs"][0]
            require(control["case"]["parameters"] == manifest.config["parameters"], "Nominal control changed")
            cases = [control] + [row for row in saved["runs"] if not row["state"]["converged"]]
            if control_only:
                cases = cases[:1]
            for index, previous in enumerate(cases):
                name = previous["case"]["name"]
                mode = "original_seed_control" if index == 0 else "empty_initial_mask"
                solver.initial_state = (original_seed if index == 0 else
                                        (*original_seed[:2], jnp.zeros_like(original_seed[2])))
                report.update(current_case=name, current_mode=mode, current_stages=[])
                save()
                parameters = jnp.asarray(previous["case"]["parameters"], dtype=float)

                def on_stage(stage):
                    report["current_stages"].append(serializable(stage))
                    save()
                    norm = float(np.max(np.abs(stage["state"]["scaled_residual"])))
                    print(f"{name} {mode} stage={stage['index']} {stage['status_name']} residual={norm:.6g}", flush=True)

                returned = solver.run(parameters, on_stage=on_stage)
                first = returned.stages[0]
                for actual, expected in zip((first["initial_temperature_K"], first["initial_bottom_temperature_K"],
                                             first["initial_convective_mask"]), solver.initial_state):
                    require(np.array_equal(actual, expected), "The controlled initial state changed")
                row = serializable({
                    "case": previous["case"], "mode": mode,
                    "state": returned.state._asdict(), "status_name": RceStatus(int(returned.state.status)).name,
                    "stop_reason": returned.stop_reason, "stages": returned.stages,
                    **audit_returned(column, returned.state, parameters, domains, entropy_fn, depth_fn, flux_fn),
                })
                row["previous_status"] = previous["status_name"]
                report["runs"].append(row)
                if index == 0:
                    report["baseline_reproduction"] = baseline_checks(row, read(acceptance["baseline"]["path"]))
                    require(all(report["baseline_reproduction"].values()), "Nominal control does not reproduce P7")
                report["current_stages"] = []
                save()
            if control_only:
                report.update(status="complete_nominal_control", current_case=None,
                              summary={"control_reproduced": True, "retried": 0})
                return
            retries = report["runs"][1:]
            report.update(status="complete_controlled_experiment", current_case=None,
                          summary={"retried": len(retries),
                                   "converged": sum(row["state"]["converged"] for row in retries),
                                   "remaining": [row["case"]["name"] for row in retries if not row["state"]["converged"]]})
    finally:
        report["execution_adapter"] = context.evidence()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Run the GPU mask-only intervention after its nominal control")
    mode.add_argument("--check-inputs", action="store_true", help="Load and verify real assets on CPU without solving RCE")
    mode.add_argument("--control-only", action="store_true", help="Reproduce only the nominal GPU control")
    parser.add_argument("--output", type=Path, required=True, help="New JSON output; existing evidence is never overwritten")
    args = parser.parse_args(argv)
    acceptance, saved = load_saved()
    temporary = args.output.with_name(args.output.name + ".tmp")
    if os.path.lexists(args.output) or os.path.lexists(temporary):
        raise FileExistsError("Use a new output path; preserve previous diagnostic evidence")
    report = {
        "schema_version": "exojax.p8-initialization-diagnostic/1", "created_utc": now(),
        "status": "preparing" if (args.run or args.check_inputs or args.control_only) else "saved_analysis_complete",
        "inputs": [pin(path) for path in (ACCEPTANCE, SAVED, __file__)],
        "analysis": analyze(saved), "GPU_requested": args.run or args.control_only,
        "intervention": "Change only the initial convective mask to all False; retain temperatures, parameters, active-set updates, physical inputs, tolerances, and iteration budgets.",
        "runs": [], "current_case": None, "current_stages": [],
        "scope": "Solver initialization diagnosis only; this does not certify retrieval readiness.",
    }
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")

    def save():
        report["updated_utc"] = now()
        with temporary.open("x") as stream:
            stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temporary.replace(args.output)

    try:
        if args.run or args.check_inputs or args.control_only:
            run_experiment(acceptance, saved, report, save,
                           check_inputs_only=args.check_inputs, control_only=args.control_only)
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["finished_utc"] = now()
        save()
    print(json.dumps({"status": report["status"], "output": str(args.output), "summary": report.get("summary")}), flush=True)


if __name__ == "__main__":
    main()
