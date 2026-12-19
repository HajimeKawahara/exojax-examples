"""Check finite differences and pullbacks at stalled gas equilibrium rows."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

import branch
import retry_rce_p8_prior_2026_12_15 as retry
import center_rce_p8_prior_2026_12_15 as centered
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, require


def problems(a, path):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    require(rows[0]["branch"] == a.branch and rows[0]["anchor"] == a.descriptor["source"]
            and rows[-1]["event"] == "complete", "Incomplete gas survey")
    for r in rows[1:-1]:
        for node in r.get("invalid_nodes", []):
            yield node, a.t[node], r["parameters"]
        for t in r.get("trials", []):
            if t["reason"] == "chemistry":
                x, _ = branch.predict(a, np.asarray(t["parameters"]))
                for node in t["invalid"]:
                    yield node, np.exp(x[node]), t["parameters"][:2]


def stationarity(chemistry, t, pressure, amounts, inventory):
    """Independently recover the dual in the original reference convention."""
    A = np.asarray(chemistry.formula_matrix, dtype=np.longdouble)
    n = np.asarray(amounts, dtype=np.longdouble)
    h = np.asarray(chemistry.hvector_func(t), dtype=np.longdouble)
    g = h + np.log(n / n.sum()) + np.log(np.longdouble(pressure))
    design = (A * n).T
    scale = np.linalg.norm(design, axis=0)
    normalized = np.asarray(design/scale, dtype=float)
    dual = np.zeros(len(A), dtype=np.longdouble)
    for _ in range(3):
        rhs = np.asarray(n * (g - A.T@dual), dtype=float)
        step, _, rank, _ = np.linalg.lstsq(normalized, rhs, rcond=None)
        require(rank == len(A), "Invalid chemical basis")
        dual += step/scale
    return float(np.linalg.norm(np.r_[n*(g-A.T@dual), A@n - np.asarray(inventory)]))


def probe(a, node, t, composition):
    # Retain a second real node for the entropy provider's lower boundary.
    grid = a.saved["pressure_nodes_bar"]
    indices = sorted((node, len(grid)-1 if node != len(grid)-1 else 0))
    j = indices.index(node)
    small = SimpleNamespace(config=a.config, saved=dict(a.saved, pressure_nodes_bar=[grid[i] for i in indices]))
    entropy, cfg = centered.prepare(small)

    def state(z):
        temp = jnp.asarray(a.t[indices]).at[j].set(z[0])
        gas = entropy(temp, z[1], z[2])
        value = jnp.r_[gas.specific_entropy[j]/1.e4, gas.chemistry.mmw[j], gas.chemistry.x[j]]
        return value, (gas.valid, gas.chemistry.diagnostics)

    @jax.jit
    def check(z, v):
        def f(zz):
            return state(zz)[0]
        x, y = jax.jvp(f, (z,), (v,))
        w = jnp.cos(jnp.arange(x.size))
        pull = jax.grad(lambda zz: w @ f(zz))(z)
        return x, y, w @ y, pull @ v

    run = jax.jit(state)
    z = np.array([t, *composition])
    lo, hi = (np.asarray(a.config[k])[:2] for k in ("prior_lower", "prior_upper"))
    v = np.r_[5., np.array([.1, .2])*np.where(z[1:] > .5*(lo+hi), -1., 1.)]

    def sample(step):
        point = z + step*v
        require(np.all((lo <= point[1:]) & (point[1:] <= hi)), "Composition outside prior")
        value, (valid, d) = jax.block_until_ready(run(point))
        require(np.all(valid) and np.all(d.valid) and np.all(d.converged)
                and np.all(np.isfinite(value)) and d.final_residual[j] <= cfg.chemistry_epsilon
                and d.charge_relative_error[j] <= cfg.conservation_rtol
                and d.element_relative_error[j] <= cfg.conservation_rtol, "Invalid chemistry probe")
        return np.asarray(value), d

    y, info = sample(0.)
    temp = jnp.asarray(a.t[indices]).at[j].set(t)
    earlier = jax.jit(retry.prepare(small)[0].chemistry.evaluate)(temp, *composition)
    current = jax.jit(entropy.chemistry.evaluate)(temp, *composition)
    require(np.all(current.diagnostics.valid), "Standalone verification failed")
    kkt = stationarity(entropy.chemistry, t, grid[node], current.n[j], current.b)
    delta_x = float(np.max(abs(earlier.x[j]-current.x[j])))
    np.testing.assert_allclose(current.x[j], y[2:], atol=1.e-12, rtol=1.e-10)
    x, dy, jvp, vjp = map(np.asarray, jax.block_until_ready(check(z, v)))
    np.testing.assert_allclose(x, y, rtol=1.e-10, atol=1.e-11)
    scale = abs(float(jvp-vjp))/(1.e-10 + 1.e-8*abs(float(jvp)))
    comparisons = []
    for h in (.001, .0001):
        # Second-order inward difference also covers box corners.
        fd = (4.*(sample(h)[0]-y) - (sample(2*h)[0]-y))/(2*h)
        error = abs(fd-dy)/(1.e-8+1.e-4*abs(dy))
        comparisons.append(dict(step=h, max_scaled=float(np.max(error)), component=int(np.argmax(error))))
    return dict(branch=a.branch, node=node, pressure_bar=grid[node], parameters=z.tolist(), direction=v.tolist(),
                final_iterations=int(info.iterations[j]), residual=float(info.final_residual[j]),
                element=float(info.element_relative_error[j]), charge=float(info.charge_relative_error[j]),
                jvp=float(jvp), vjp=float(vjp), transpose_scaled=scale, differences=comparisons,
                previous_converged=bool(earlier.diagnostics.valid[j]),
                previous_residual=float(earlier.diagnostics.final_residual[j]),
                maximum_mole_fraction_change=delta_x, original_kkt=kkt,
                passed=bool(kkt <= cfg.chemistry_epsilon and delta_x <= 1.e-10 and scale <= 1.
                            and all(c["max_scaled"] <= 1. for c in comparisons)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = [__file__, branch.__file__, centered.__file__, centered.element_basis.__file__,
             retry.__file__, retry.chemistry.__file__, retry.fixed.__file__,
             retry.fixed.checked.__file__, *args.sources]
    inputs = list(map(pin, files))
    results = []
    for path in args.sources:
        a = retry.fixed.checked.anchor(json.loads(path.read_text().splitlines()[0])["branch"])
        for problem in problems(a, path):
            item = probe(a, *problem)
            print(item, flush=True)
            results.append(dict(source=str(path.resolve().relative_to(ROOT)), **item))
            jax.clear_caches()
    require(results and list(map(pin, files)) == inputs, "Missing cases or source drift")
    with args.output.open("x") as stream:
        print(json.dumps(dict(inputs=inputs, results=results, passed=all(r["passed"] for r in results),
            runtime=retry.fixed.provenance(), scope="Isolated target and boundary rows. No radiation."),
            allow_nan=False, indent=2), file=stream)
