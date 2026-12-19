"""Open the accepted P7 atmosphere on CPU for an independent recovery check."""

from contextlib import contextmanager

import jax
import numpy as np

from _rce_observation import load_emission_candidate
from _rce_wasp18b_assets import load_manifest
from _rce_wasp18b_p8_check import reviewed_context
from diagnose_rce_wasp18b_p8_visible_equilibrium_merged import compatibility
from diagnose_rce_wasp18b_p8_initialization import (
    ACCEPTANCE, ROOT, SAVED, load_saved, prepare_accepted_column, read, require,
)
from rce_wasp18b_final8_prior import column_domains, source_metadata
import rce_wasp18b_forward as forward

NOMINAL = ROOT / "results/rce_wasp18b_p8_spectral_derivatives_complete.json"
PLAN = ROOT / "results/rce_wasp18b_final8_prior_plan.json"


@contextmanager
def opened(report, checkpoint):
    """Use the historical column, checked CKD binding and explicit CPU provenance."""
    accepted, original = load_saved()
    require(jax.default_backend() == "cpu" and jax.config.x64_enabled, "Use CPU float64")
    with compatibility(report), reviewed_context(report) as context:
        runtime = forward.provenance()
        for key in ("jax", "jaxlib", "x64", "exogibbs_code_sha256"):
            require(runtime[key] == accepted["runtime"][key], f"Runtime changed: {key}")
        report.update(runtime=runtime, manifest=accepted["manifest"], observation_sha256=original["observation_sha256"])
        checkpoint("manifest")
        manifest = load_manifest(accepted["manifest"]["path"])
        require(manifest.config == original["configuration"] and manifest.sha256 == original["asset_sha256"],
                "Changed P7 assets")
        observation = load_emission_candidate(read(PLAN)["observation"])
        require(observation.sha256 == original["observation_sha256"], "Changed P7 observations")
        checkpoint("column")
        column = prepare_accepted_column(manifest, observation, report)
        require(column_domains(column, source_metadata()) == original["domains"], "Changed P7 domains")
        column.solver_options["max_residual_fallback"] = True
        cfg = original["configuration"]
        row = read(NOMINAL)["evaluations"][0]
        require(row["parameters"] == cfg["parameters"] and row["state"]["status"] == 0
                and row["state"]["converged"] and row["status"] == "valid", "Missing P7 nominal control")
        report.update(parameters=cfg["parameters"], prior_lower=cfg["prior_lower"], prior_upper=cfg["prior_upper"],
                      sigma=np.asarray(observation.uncertainty).tolist())
        checkpoint("prepared")
        yield column, context, row
