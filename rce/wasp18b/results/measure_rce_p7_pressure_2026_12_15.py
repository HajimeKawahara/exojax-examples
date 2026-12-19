"""Recompute the P7 candidate on the three original interior pressure grids.

Keep both endpoint layers. Compare the temperature matrix with a direct JVP
through the native model and verify the three implicit directions independently.
Every comparison retains the complete high resolution observation.
"""

import argparse
import gc
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

import _rce_wasp18b_p8_banded_sequential_jacobian as banded
import _rce_wasp18b_p8_layer_bounded_opacity as opacity
import _rce_wasp18b as physical
import check_rce_p7_current_2026_12_15 as current
import diagnose_rce_wasp18b_p8_cell_source_ncp_v3 as source
import measure_rce_p8_matched_2026_12_15 as matched
import rce_wasp18b_validation as grids
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify


pilot = current.initial.audit.trial
job = pilot.job
LAYERS = (32, 62, 122)
FILES = [__file__, grids.__file__, banded.__file__, opacity.__file__, matched.__file__,
         physical.__file__, source.__file__, source.cell.__file__]
SCOPE = "Interior subdivision in the P7 pressure model at the candidate initialization. Fixed endpoints and line tables."


def design(layers):
    a = matched.anchor()
    meta, plan, files = current.experiment()
    require(plan["starts"][0] == a.p.tolist() and np.array_equal(plan["observed"], a.observed)
            and np.array_equal(plan["sigma"], a.sigma) and not a.mask.any(), "Different conditional target")
    original = a.saved["variant_case"]["pressure_boundaries_bar"]
    case = grids.inner_refinement_grids(original)[LAYERS.index(layers)]
    case.update(initial_temperature_K=None, settings={})
    nodes = np.r_[case["pressure_centers_bar"], original[-1]]
    old = a.saved["pressure_nodes_bar"]
    require(len(nodes) == layers+1 and np.allclose(nodes[[0,-2,-1]], np.array(old)[[0,-2,-1]],
            rtol=1.e-12, atol=0.), "Different endpoint")
    x = np.interp(np.log(nodes), np.log(old), a.x) if layers != 32 else a.x.copy()
    x[[0, -2, -1]] = a.x[[0, -2, -1]]
    sources = matched.checked.setup.unique_inputs([*files, *a.descriptor.values(), *map(pin, FILES)])
    return a, meta, case, nodes, x, sources


def operator(column, context, p, save):
    """Keep pressure-local opacity derivatives and complete vertical transfer."""
    n = len(column.nodes)
    thermal = banded.prepare_local_jacobian(column, context, p, band_batch=96)

    def residual(y):
        t = jnp.exp(y[:n])
        state = column.evaluate(t[:-1], t[-1], y[n:])
        return jnp.r_[state.net_flux-column.internal_flux, state.stability_excess], state.physics_valid

    direct = context.bind(residual, column)
    tangent = context.bind(lambda y, d: jax.jvp(residual, (y,), (d,), has_aux=True), column)

    def action(x, d):
        q, dq, valid = jax.block_until_ready(tangent(jnp.r_[x, p], jnp.asarray(d)))
        require(valid and np.isfinite(q).all() and np.isfinite(dq).all(), "Invalid native action")
        return np.array(q), np.array(dq)

    def evaluate(x, point, *, derivative):
        require(np.array_equal(point, p) and column.temperature_valid(np.exp(x[:-1]), np.exp(x[-1]), p),
                "Invalid pressure trial")
        if not derivative:
            q, ok = jax.block_until_ready(direct(jnp.r_[x, p]))
            require(ok and np.isfinite(q).all(), "Invalid native state")
            return np.asarray(q), None
        q, j, _ = thermal(x)
        v = np.cos(np.arange(n))
        primal, dt = action(x, np.r_[v, np.zeros(3)])
        # Only the blocked sum and vertical derivative use the local factorization.
        test = compare(q, primal, j@v, dt)
        b = []
        for u in np.eye(3):
            value, du = action(x, np.r_[np.zeros(n), u])
            require(np.array_equal(primal, value), "Different native primals")
            b.append(du)
        matrix = np.c_[j, np.array(b).T]
        save("matrix", x=x, q=q, jacobian=matrix, value=primal, response=dt, check=test)
        return q, matrix

    return evaluate, action


def compare(q, primal, prediction, value):
    n = (len(q)+1)//2
    delta = abs(np.subtract(q, primal))
    error = np.max(abs(np.subtract(prediction, value))/(1.e-4 + 1.e-4*abs(np.asarray(value))))
    require(max(delta[:n]) <= .001 and max(delta[n:]) <= 1.e-8 and error <= 1.,
            "Different native temperature action")
    return dict(flux=float(max(delta[:n])), stability=float(max(delta[n:])), scaled=float(error))


def directions(t, dt):
    return np.c_[(np.asarray(dt)/np.asarray(t)[:, None]).T, np.eye(3)]


def run(layers, out):
    """Write native and blocked comparisons before moving on to spectroscopy."""
    a, meta, case, nodes, x, inputs = design(layers)
    report = dict(inputs=inputs, case=case, pressure_nodes_bar=nodes, scope=SCOPE)
    start = monotonic()

    def checkpoint(label):
        print(round(monotonic()-start, 2), label, flush=True)
        require(monotonic()-start < 25000., "Time budget")

    with out.open("x") as f:
        def save(event, **contents):
            data = job.serializable(dict(event=event, **contents))
            print(json.dumps(data, allow_nan=False), file=f, flush=True)
            checkpoint(event)

        with pilot.gas.opened(report, checkpoint) as (base, context, _), \
                opacity.layer_bounded_opacity(report, layer_batch=8):
            gas = pilot.gas.gas
            profile = gas.equilibrium_profile
            solver = pilot.gas.element_basis.with_centering(
                profile, gas.equilibrium, gas.EquilibriumInit, tuple(base.temperature_range))
            with patch.object(gas, "equilibrium_profile", solver):
                column = grids.variant_column(base, case)
            require(gas.equilibrium_profile is profile, "Unrestored gas solver")
            report["variant_gas_restored"] = True
            n, p, internal = len(nodes), a.p, float(column.internal_flux)
            report.update(internal_flux=internal)
            report["nodes"] = column.nodes
            require(column.pressure.size == layers and len(column.ckd) == 8
                    and physical.absorption_fluxes is not source.cell.absorption_fluxes
                    and np.allclose(nodes, column.nodes, rtol=1.e-12, atol=0.)
                    and internal == meta["internal_flux"]
                    and np.array_equal(column.temperature_range, [1500., 4500.]), "Changed atmosphere")
            save("model", report=report, parameters=p, x=x)
            forward, action = operator(column, context, p, save)
            native = job.host.host_solver(column.solver_arguments, dict(column.solver_options, max_iterations=1,
                max_active_set_iterations=1, valid_temperature=column.temperature_valid),
                context.bind(column.evaluate, column))
            with patch.object(current, "predict", lambda *_: (x.copy(), np.zeros(layers, dtype=bool))):
                root = current.solve(None, p, forward, native, internal, checkpoint)
            save("root", **root)
            t = np.asarray(root["temperature"])
            for k, v in enumerate(directions(t, root["temperature_response"])):
                value, dq = action(np.log(t), v)
                test = compare(root["q"], value, root["jacobian"]@v, dq)
                save("direction", index=k, direction=v, value=value, response=dq, check=test)
            del forward, native, action
            jax.clear_caches()
            gc.collect()

            def completed(i, count, _):
                if i == 1 or i%10 == 0 or i == count:
                    checkpoint(f"resolved {i}/{count}")

            def observe(name):
                spectra = pilot.controls.check.shared.prepare(column, workers=1)
                f0, j0, details = spectra([t], [p], [root["temperature_response"]], completed)
                pilot.accept([p], f0, j0, details, {})
                save(name, prediction=f0, response=j0, diagnostics=details)

            with job.model.accepted_coefficient_reader(column, report):
                observe("spectrum")
                # Reuse exactly this atmosphere with the resolved source used by P8.
                jax.clear_caches()
                gc.collect()
                with source.configured(report):
                    require(physical.absorption_fluxes is source.cell.absorption_fluxes, "Missing cell source")
                    observe("cell")
                require(report["cell_source_reconstruction"]["restored"], "Unrestored source")
        for item in inputs:
            verify(item)
        save("complete", report=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run"))
    parser.add_argument("layers", type=int, choices=LAYERS)
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    if args.mode == "plan":
        a, _, _, nodes, x, files = design(args.layers)
        print(a.p, len(nodes), len(files), np.exp(x).min(), np.exp(x).max())
    else:
        require(args.output, "Missing output path")
        run(args.layers, args.output)
