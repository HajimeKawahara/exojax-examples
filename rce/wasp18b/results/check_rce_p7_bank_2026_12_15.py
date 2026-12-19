"""Re-evaluate the chemical state of every archived prior anchor on the P7 grid."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

import _rce_p7_centered_2026_12_15 as centered
import _rce_wasp18b_p8_model as model
import check_rce_p8_chemistry_derivatives_2026_12_15 as checks
from preflight_rce_wasp18b_p8_opacity_completion import pin, read, require, verify


def inputs():
    saved = read(centered.setup.SAVED)
    bank = model.root_bank(saved)
    files = [__file__, centered.setup.SAVED, model.__file__, *model.BANK_INPUTS]
    return saved, bank, [*map(pin, files), *centered.inputs()]


def measure():
    saved, bank, sources = inputs()
    config, domain = saved["configuration"], saved["domains"]
    grid = domain["chemistry_pressure_bar"]
    a = SimpleNamespace(config=config, saved=dict(variant_case=config["column"], domains=domain,
                        pressure_nodes_bar=grid, temperature_range_K=domain["temperature_K"]))
    controls = []
    for prepare in (checks.retry.fixed.prepare, checks.centered.prepare):
        entropy, settings = prepare(a)

        @jax.jit
        def evaluate(x, p):
            state = entropy(jnp.exp(x), p[0], p[1])
            return state.valid, state.chemistry

        results = []
        for i, row in enumerate(bank):
            t = np.r_[row["state"]["temperature"], row["state"]["bottom_temperature"]]
            p = np.asarray(row["case"]["parameters"])
            x = np.log(t)
            ok, gas = jax.block_until_ready(evaluate(x, p))
            bad = np.flatnonzero(~np.asarray(ok))
            d = gas.diagnostics
            require(np.all(d.in_domain) and np.all(np.isfinite(gas.x)) and np.array_equal(ok, d.valid),
                    "Unexpected thermodynamic status")
            result = dict(case=row["case"]["name"], parameters=p.tolist(), minimum_K=float(t.min()),
                          maximum_K=float(t.max()), invalid=bad.tolist(), residual=float(d.final_residual.max()),
                          max_conservation=float(max(d.element_relative_error.max(), d.charge_relative_error.max())))
            if not controls:
                result["fractions"] = np.asarray(gas.x)
            else:
                previous = controls[0][i]
                result["largest_fraction_change"] = float(np.max(abs(gas.x-previous.pop("fractions"))))
                result["recovered"] = [dict(node=k, residual=float(d.final_residual[k]),
                    original_kkt=checks.stationarity(entropy.chemistry, jnp.exp(jnp.asarray(x[k])),
                                                     grid[k], gas.n[k], gas.b)) for k in previous["invalid"]]
                print(i, previous["invalid"], result["invalid"], result["residual"], flush=True)
            results.append(result)
        controls.append(results)
    for item in sources:
        verify(item)
    passed = all(not c["invalid"] and c["residual"] <= settings.chemistry_epsilon
                 and c["max_conservation"] <= settings.conservation_rtol
                 and c["largest_fraction_change"] < 1.e-10
                 and all(r["original_kkt"] <= settings.chemistry_epsilon for r in c["recovered"])
                 for c in controls[1])
    return dict(schema="exojax.p7-prior-chemistry/1", inputs=sources, cold=controls[0], centered=controls[1],
                initial_stalls=[i for i, r in enumerate(saved["runs"]) if not r["state"]["converged"]],
                passed=bool(passed), scope="Archived prior profiles. This check covers only the gas state.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = measure()
    with args.output.open("x") as stream:
        print(json.dumps(result, indent=2, allow_nan=False), file=stream)
    print(result["passed"])
