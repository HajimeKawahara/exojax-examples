"""Reconstruct the first P7 gas stall and verify an equivalent objective."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

import analyze_rce_p7_shared_2026_12_15 as shared
import check_rce_p8_chemistry_derivatives_2026_12_15 as checks
from preflight_rce_wasp18b_p8_opacity_completion import pin, read, require


def run():
    evidence = shared.verified()
    source = shared.check.SOURCE
    job = shared.check.initial
    original = read(job.setup.SAVED)
    config = original["configuration"]
    grid = original["domains"]["chemistry_pressure_bar"]
    bounds = original["domains"]["temperature_K"]
    rows = list(map(json.loads, source.read_text().splitlines()))
    require(source.read_bytes().startswith(shared.REFERENCE.read_bytes()) and len(rows) == 14
            and rows[-1]["event"] == "failed" and rows[-1]["error"] == "Invalid chemical equilibrium"
            and len(rows[10]["points"]) == 6 and [r["parameters"] for r in rows[11:13]] == rows[10]["points"][:2],
            "Changed failed evaluation")
    theta = np.asarray(rows[10]["points"][2])
    head = rows[0]
    q, j, x, m = (np.asarray(head[k]) for k in ("q", "matrix", "x", "mask"))
    dx, _ = checks.branch.active_step(q+j[:, 33:]@(theta-config["parameters"]), j[:, :33], m)
    t = jnp.exp(jnp.asarray(x+dx))
    a = SimpleNamespace(config=config, t=np.asarray(t), branch="nominal",
        saved=dict(variant_case=config["column"], domains=original["domains"],
                   pressure_nodes_bar=grid, temperature_range_K=bounds))
    stationarity = checks.stationarity
    samples = []
    states = []
    for prepare in (checks.retry.fixed.prepare, checks.centered.prepare):
        entropy, cfg = prepare(a)

        @jax.jit
        def evaluate(z, p):
            return entropy(z, p[0], p[1])

        result = jax.block_until_ready(evaluate(t, theta))
        gas = result.chemistry
        d = gas.diagnostics
        states.append(gas)
        samples.append(dict(invalid=np.flatnonzero(~np.asarray(result.valid)).tolist(),
            residual=d.final_residual.tolist(), iterations=d.iterations.tolist(),
            element=d.element_relative_error.tolist(), charge=d.charge_relative_error.tolist(),
            status=d.status.tolist(), in_domain=bool(np.all(d.in_domain))))
    failed = samples[0]["invalid"]
    require(failed == [6] and not samples[1]["invalid"] and all(s["in_domain"] for s in samples),
            "Gas stall or recovery did not reproduce")
    i = failed[0]
    residual = stationarity(entropy.chemistry, t[i], grid[i], states[1].n[i], states[1].b)
    delta = float(np.max(abs(states[1].x-states[0].x)))
    derivative = checks.probe(a, i, float(t[i]), theta[:2])
    require(derivative["passed"] and residual <= cfg.chemistry_epsilon and delta < 1.e-10
            and max(samples[1]["residual"]) <= cfg.chemistry_epsilon
            and max(samples[1]["element"]+samples[1]["charge"]) <= cfg.conservation_rtol,
            "Unverified retry")
    files = [__file__, source, source.with_suffix(".log"), shared.RESULT, checks.__file__,
             checks.centered.__file__, checks.centered.element_basis.__file__,
             checks.retry.__file__, checks.retry.chemistry.__file__, checks.retry.fixed.__file__]
    return dict(schema="exojax.p7-gas-retry/1", inputs=[*map(pin, files), *evidence["inputs"]],
        parameters=theta.tolist(), temperature_K=t.tolist(), node=i, pressure_bar=grid[i],
        cold=samples[0], centered=samples[1], original_kkt=residual, maximum_mole_fraction_change=delta,
        tolerance=cfg.chemistry_epsilon, derivative=derivative, passed=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run()
    with args.output.open("x") as stream:
        print(json.dumps(report, allow_nan=False, indent=2), file=stream)
    print(report["original_kkt"], report["derivative"]["passed"])
