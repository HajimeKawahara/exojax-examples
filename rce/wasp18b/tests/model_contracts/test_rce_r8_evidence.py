"""Recheck a necessary equilibrium condition on a portable R8 state extract.

No opacity, radiation or nonlinear solve is rerun. A failed archived candidate
does not imply that equilibrium is absent or that a CKD assumption is false.
"""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mceg.schema_v06")
sp = pytest.importorskip("sympy")
from mceg import load_contract, to_sympy

ROOT = Path(__file__).resolve().parents[2]


def test_archived_c482_candidate_fails_shared_equilibrium_condition():
    record = json.loads((ROOT / "mceg/evidence/rce_review/wasp18b_r8.json").read_text())
    contract = load_contract(ROOT / "mceg/contracts/radiative_convective_equilibrium.yaml")
    equations = {item.id.rsplit(".", 1)[-1]: to_sympy(item.sympy) for item in contract.equations}
    state, criteria = record["final_state"], record["criteria"]
    temperature = np.asarray(state["temperature_K"])
    pressure = np.asarray(state["pressure_nodes_bar"])
    flux_error = np.asarray(state["radiative_flux_minus_internal_cgs"])
    excess = np.asarray(state["stability_excess"])
    archived_mask = np.asarray(state["certificate_mask"])
    assert np.all((archived_mask == 0) | (archived_mask == 1))
    mask = archived_mask.astype(int)
    assert temperature.shape == pressure.shape == flux_error.shape == (483,)
    assert excess.shape == mask.shape == (482,)
    assert np.all(np.isfinite(np.r_[temperature, pressure, flux_error, excess]))
    assert np.all(temperature > 0.) and np.all(pressure > 0.) and np.all(np.diff(pressure) > 0.)

    def evaluate(name, **values):
        expression = equations[name].rhs
        symbols = sorted(expression.free_symbols, key=lambda symbol: symbol.name)
        return sp.lambdify(symbols, expression, "numpy")(*(values[s.name] for s in symbols))

    internal = criteria["internal_flux_cgs"]
    top = evaluate("top_residual", F_rad_top=flux_error[0]+internal, F_int=internal,
                   flux_scale=criteria["flux_tolerance_cgs"])
    interior = evaluate("fixed_mask_residual", m=mask, g=excess,
        stability_scale=criteria["stability_tolerance"], F_rad=flux_error[1:]+internal,
        F_int=internal, flux_scale=criteria["flux_tolerance_cgs"])
    largest = float(np.max(np.abs(np.r_[top, interior])))
    np.testing.assert_allclose(largest,
        record["recorded_diagnostics"]["maximum_scaled_equality_residual"], rtol=1.e-12)
    # The archived state misses even the native tolerance, before the stricter
    # candidate threshold and complementarity margins could certify it.
    assert largest > 1. and largest > criteria["strict_candidate_scaled_equality_limit"]
    assert int(np.argmax(excess)) == 176
    assert excess[176] > criteria["stability_tolerance"]
    assert record["run"]["evidence_audit_passed"]
    assert record["run"]["stop_reason"] == "no_decreasing_step"
    assert not record["run"]["equilibrium_verified"]
