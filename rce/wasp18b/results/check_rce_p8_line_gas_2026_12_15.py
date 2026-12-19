"""Recheck CPU gas equilibrium at the two fixed resolved-line profiles."""

import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

import check_rce_p8_chemistry_derivatives_2026_12_15 as check
import measure_rce_p8_line_tables_2026_12_15 as line
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify


FIRST = ROOT / "results/rce_p8_line_tables_2026_12_15_a_0.json"
RESULT = ROOT / "results/rce_p8_line_gas_2026_12_15.json"
FILES = [__file__, FIRST, FIRST.with_suffix(".log"), check.__file__, check.centered.__file__,
         check.retry.fixed.__file__, check.centered.element_basis.__file__,
         ROOT/"examples/_rce_chemistry.py"]


def measure(a, prepare):
    entropy, cfg = prepare(a)
    gas = entropy.chemistry

    def fields(x):
        u, p = x[:-3], x[-3:]
        state = gas(u, p[0], p[1])
        return (u, p, state), state.diagnostics

    z, _, d = jax.linearize(jax.jit(fields), jnp.asarray(np.r_[a.t, a.p]), has_aux=True)
    invalid = np.flatnonzero(~np.array(d.valid & d.converged)).tolist()
    require(jnp.all(d.in_domain) and np.array_equal(gas.pressure_bar, a.saved["pressure_nodes_bar"]),
            "Changed pressure or invalid thermochemical domain")
    return gas, cfg, z[2], dict(invalid=invalid, peak=float(np.max(d.final_residual)),
             max_iterations=int(np.max(d.iterations)), charge=float(np.max(d.charge_relative_error)),
             elements=float(np.max(d.element_relative_error)))


def analyze():
    first = read(FIRST)
    files = list(map(pin, FILES))
    require(first["status"] == "incomplete" and first["branch"] == "a" and first["chunks"] == []
            and first["error"] == "ValueError: Invalid reference state", "Changed original stop")
    checks = {}
    for name in ("a", "b"):
        a, _, inputs = line.inputs(name)
        require(name != "a" or inputs == first["inputs"], "Changed original inputs")
        for f in inputs:
            verify(f)
        files.extend(inputs)
        inputs0, cfg, cold, initial = measure(a, check.retry.original)
        print(name, initial, flush=True)
        gas, cfg1, state, new = measure(a, check.centered.prepare)
        print(name, new, flush=True)
        delta = float(np.max(abs(state.x-cold.x)))
        require(cfg == cfg1 and cfg.chemistry_epsilon == 3.e-14 and not new["invalid"] and
                new["peak"] <= cfg.chemistry_epsilon and delta < 1.e-10 and
                max(new["charge"], new["elements"]) <= cfg.conservation_rtol and
                np.array_equal(state.b, cold.b) and np.array_equal(inputs0.formula_matrix, gas.formula_matrix),
                "Inconsistent composition or tolerance")
        cases = []
        for i in initial["invalid"]:
            t = float(a.t[i])
            kkt = check.stationarity(gas, t, a.saved["pressure_nodes_bar"][i], state.n[i], state.b)
            probe = check.probe(a, i, t, a.p[:2])
            require(probe["passed"] and kkt <= cfg.chemistry_epsilon, "Unverified derivative or primal")
            cases.append(dict(temperature_K=t, pressure_bar=a.saved["pressure_nodes_bar"][i],
                    initial_residual=float(cold.diagnostics.final_residual[i]),
                    final_residual=float(state.diagnostics.final_residual[i]), original_kkt=kkt, probe=probe))
        checks[name] = dict(initial=initial, centered=new, nodes=len(a.t), cases=cases, maximum_delta_x=delta)
    require(checks["a"]["initial"]["invalid"] == [11], "Original invalid node did not repeat")
    return dict(schema="exojax.p8-line-gas/1", branches=checks, tolerance=cfg.chemistry_epsilon,
                inputs=line.checked.setup.unique_inputs(files), passed=True)


if __name__ == "__main__":
    result = analyze()
    with RESULT.open("x") as stream:
        print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True), file=stream)
