"""Compare bounded least-squares merits at the saved minimax stalls.

This host diagnostic changes the search merit, not the equilibrium equations
or their acceptance tolerances. The heating merit uses successive flux
differences and the bottom flux error, an invertible residual transformation.
Stop on an accepted state needing convection; do not force a radiative root.
"""

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares

from diagnose_rce_wasp18b_p8_initialization import (
    ROOT, load_saved, now, pin, prepare_accepted_column, read, require,
)
from diagnose_rce_wasp18b_p8_fallback import reviewed_context


class PilotStop(Exception):
    pass


def residual_transform(size, merit):
    transform = np.eye(size)
    if merit == "heating":
        transform[:-1] -= np.eye(size)[1:]
    return transform


def run(args, report, save):
    os.environ.setdefault("JAX_PLATFORMS", "cuda")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    sys.path[:0] = [str(ROOT / "examples"), str(ROOT / "src"), str(ROOT / "results")]
    import jax
    import jax.numpy as jnp
    from _rce_observation import load_emission_candidate
    from _rce_wasp18b_assets import load_manifest
    from exojax.atm.rce_device import _dense_jacobian, _scaled_residual
    import rce_wasp18b_forward as forward
    from rce_wasp18b_final8_prior import column_domains, source_metadata
    from rce_wasp18b_validation import serializable

    started = perf_counter()
    jax.config.update("jax_enable_x64", True)
    require(jax.default_backend() == "gpu", "Use the GPU backend")
    accepted, original = load_saved()
    saved = read(args.input)
    require(saved["status"] == "complete"
            and saved["schema_version"] == "exojax.p8-minimax-pilot/1",
            "Expected completed minimax input")
    for entry in saved["inputs"]:
        require(pin(entry["path"])["sha256"] == entry["sha256"],
                f"Changed input: {entry['path']}")

    with reviewed_context(report) as context:
        runtime = forward.provenance()
        for key in ("jax", "jaxlib", "x64", "exogibbs_code_sha256"):
            require(runtime[key] == accepted["runtime"][key], f"Runtime changed: {key}")
        report["provenance"] = runtime
        manifest = load_manifest(accepted["manifest"]["path"])
        require(manifest.config == original["configuration"]
                and manifest.sha256 == original["asset_sha256"], "Accepted model changed")
        observation = load_emission_candidate(
            read(ROOT / "results/rce_wasp18b_final8_prior_plan.json")["observation"])
        require(observation.sha256 == original["observation_sha256"], "Observation changed")
        column = prepare_accepted_column(manifest, observation, report)
        require(column_domains(column, source_metadata()) == original["domains"],
                "Domains changed")
        ft, st = column.solver_options["flux_atol"], column.solver_options["stability_atol"]
        require(column.solver_options["flux_rtol"] == 0, "Unexpected relative tolerance")
        lo, hi = np.log(column.temperature_range)

        def evaluate(u, parameters, mask):
            temperature = jnp.exp(u)
            c = column.evaluate(temperature[:-1], temperature[-1], parameters)
            return _scaled_residual(c, mask, column.internal_flux, ft, st), c

        def linearize(u, parameters, mask):
            return _dense_jacobian(lambda x: evaluate(x, parameters, mask)[0],
                                   u, "sequential")

        evaluate_fn = context.bind(evaluate, column)
        linearize_fn = context.bind(linearize, column)
        report.update(status="running", flux_tolerance_cgs=ft, stability_tolerance=st)
        save()
        for source in saved["cases"]:
            require(not any(source["convective_mask"]), "Expected radiative seeds")
            for merit in args.merits:
                if perf_counter() - started >= args.max_seconds:
                    report.update(status="time_budget", current_case=None)
                    return
                parameters = jnp.asarray(source["case"]["parameters"])
                mask = jnp.asarray(source["convective_mask"])
                u0 = np.asarray(jnp.log(jnp.asarray(source["temperature_K"])))
                transform = residual_transform(u0.size, merit)
                scale = max(1., float(np.max(np.abs(transform @ source["residual"]))))
                # x=0 has initial trust radius one, hence ||delta log(T)||_2 <= 0.05.
                step_scale = 0.05
                item = dict(case=source["case"], merit=merit, evaluations=[],
                            accepted=[], converged=False)
                report["cases"].append(item)
                report["current_case"] = dict(case=source["case"], merit=merit)
                cache = {}
                accepted_state = None

                def check_time():
                    if perf_counter() - started >= args.max_seconds:
                        raise PilotStop("wall_time_budget")

                def fun(x):
                    check_time()
                    u = u0 + step_scale * x
                    f, c = jax.block_until_ready(evaluate_fn(jnp.asarray(u), parameters, mask))
                    f = np.asarray(f)
                    valid = bool(c.physics_valid) and np.all(np.isfinite(f))
                    valid = bool(valid and np.all(np.isfinite(c.stability_excess)))
                    cache.update(x=x.copy(), u=u.copy(), residual=f.copy(), column=c, valid=valid)
                    item["evaluations"].append(dict(index=len(item["evaluations"]),
                        physics_valid=valid, temperature_K=np.exp(u).tolist(),
                        max_scaled_residual=float(np.max(np.abs(f))) if valid else None,
                        merit_norm=float(np.linalg.norm(transform @ f / scale)) if valid else None))
                    if len(item["evaluations"]) == 1:
                        require(valid and np.max(np.abs(f - source["residual"])) <= 0.01,
                                "Saved residual mismatch")
                    save()
                    return transform @ f / scale if valid else np.full(u.size, np.nan)

                def jac(x):
                    nonlocal accepted_state
                    check_time()
                    require(np.array_equal(x, cache["x"]), "Unexpected optimizer call order")
                    require(cache["valid"], "Invalid accepted physics")
                    accepted_state = dict(cache)
                    f, c = cache["residual"], cache["column"]
                    norm = float(np.max(np.abs(f)))
                    item["accepted"].append(dict(evaluation=len(item["evaluations"])-1,
                        max_scaled_residual=norm,
                        merit_norm=float(np.linalg.norm(transform @ f / scale))))
                    print(f"{source['case']['name']} {merit} accepted={len(item['accepted'])} "
                          f"nfev={len(item['evaluations'])} residual={norm:.9g}", flush=True)
                    save()
                    if np.any(np.asarray(c.stability_excess) > st):
                        raise PilotStop("convective_mask_change_required")
                    if norm <= 1:
                        raise PilotStop("fixed_mask_root")
                    matrix = np.asarray(jax.block_until_ready(
                        linearize_fn(jnp.asarray(cache["u"]), parameters, mask)))
                    require(np.all(np.isfinite(matrix)), "Nonfinite Jacobian")
                    item["last_jacobian"] = matrix.tolist()
                    return step_scale * (transform @ matrix) / scale

                stop = "optimizer_finished"
                try:
                    fitted = least_squares(fun, np.zeros(u0.size), jac=jac,
                        bounds=((lo-u0)/step_scale, (hi-u0)/step_scale),
                        ftol=1e-12, xtol=1e-12, gtol=1e-12,
                        max_nfev=args.max_evaluations)
                    item["optimizer"] = dict(status=int(fitted.status),
                        message=fitted.message, optimality=float(fitted.optimality),
                        nfev=int(fitted.nfev), njev=int(fitted.njev))
                except PilotStop as error:
                    stop = str(error)
                if accepted_state is not None:
                    u, f, c = (accepted_state[k] for k in ("u", "residual", "column"))
                    flux_error = np.asarray(c.net_flux) - column.internal_flux
                    converged = bool(np.max(np.abs(f)) <= 1
                        and np.max(np.abs(flux_error)) <= ft
                        and np.max(c.stability_excess) <= st)
                    item.update(temperature_K=np.exp(u).tolist(), residual=f.tolist(),
                        convective_mask=np.asarray(mask).tolist(),
                        column=serializable(c._asdict()), converged=converged)
                    if converged:
                        stop = "converged"
                item["stop_reason"] = stop
                save()
        report.update(status="complete", current_case=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--merits", nargs="+", choices=("native", "heating"),
                        default=["native", "heating"])
    parser.add_argument("--max-evaluations", type=int, default=45)
    parser.add_argument("--max-seconds", type=float, default=1200)
    args = parser.parse_args()
    require(args.max_evaluations > 0 and 0 < args.max_seconds <= 1500, "Invalid pilot budgets")
    temporary = args.output.with_name(args.output.name + ".tmp")
    require(not os.path.lexists(args.output) and not os.path.lexists(temporary),
            "Preserve existing outputs")
    report = dict(schema_version="exojax.p8-merit-pilot/1", status="preparing",
        created_utc=now(), inputs=[pin(args.input), pin(__file__),
            pin(ROOT / "continuation/diagnose_rce_wasp18b_p8_fallback.py")], cases=[],
        maximum_evaluations=args.max_evaluations, maximum_seconds=args.max_seconds,
        scope="Bounded fixed-mask least-squares comparison; native RCE tolerances retained.")

    def save():
        report["updated_utc"] = now()
        with temporary.open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(args.output)

    with args.output.open("x") as stream:
        json.dump(report, stream)
    try:
        run(args, report, save)
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["finished_utc"] = now()
        save()


if __name__ == "__main__":
    main()
