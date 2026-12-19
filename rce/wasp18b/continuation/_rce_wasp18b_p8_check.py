"""Shared pinned-model setup and checkpoints for bounded P8 checks."""

from contextlib import contextmanager
import json
import os
import sys

import numpy as np

from diagnose_rce_wasp18b_p8_initialization import (
    ROOT, load_saved, now, pin, prepare_accepted_column, read, require,
)
from diagnose_rce_wasp18b_p8_fallback import reviewed_context


@contextmanager
def prepared(report):
    os.environ.setdefault("JAX_PLATFORMS", "cuda")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    sys.path[:0] = [str(ROOT / "examples"), str(ROOT / "src"), str(ROOT / "results")]
    import jax
    from _rce_observation import load_emission_candidate
    from _rce_wasp18b_assets import load_manifest
    from rce_wasp18b_final8_prior import column_domains, source_metadata
    import rce_wasp18b_forward as forward

    jax.config.update("jax_enable_x64", True)
    require(jax.default_backend() == "gpu", "Use the GPU backend")
    accepted, original = load_saved()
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
        column.solver_options["max_residual_fallback"] = True
        yield column, context, original


def audit(column, context, original, state, parameters):
    import jax
    from rce_wasp18b_final8_prior import audit_returned
    from rce_wasp18b_validation import serializable

    result = serializable(audit_returned(column, state, parameters, original["domains"],
        jax.jit(column.entropy), context.bind(column.optical_depth, column),
        context.bind(column.fluxes, column)))
    net = np.asarray(result.get("broadband_flux", {}).get("net", [np.nan]))
    result["strict_root_and_independent_flux"] = bool(
        state.converged and int(state.status) == 0 and result["finite_valid_returned_state"]
        and np.allclose(net, state.radiative_flux, rtol=1e-9, atol=1e-3)
        and np.max(np.abs(net + state.convective_flux - column.internal_flux))
        <= column.solver_options["flux_atol"])
    return result


def execute(args, schema, run, inputs):
    """Preserve existing reports and save failure evidence on every exit."""
    temporary = args.output.with_name(args.output.name + ".tmp")
    require(not os.path.lexists(args.output) and not os.path.lexists(temporary),
            "Preserve existing outputs")
    report = dict(schema_version=schema, status="preparing", created_utc=now(),
        inputs=[pin(path) for path in [__file__, *inputs]], runs=[])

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
