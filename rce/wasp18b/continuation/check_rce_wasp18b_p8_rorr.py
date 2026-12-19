"""Measure both one-sided RORR derivatives at exact sorting ties.

Ties inside a rebinned interval need not affect its derivative. Break exact
ties by the directional slope, propagate each side through every merge, and
compare their downstream radiative responses with the actual stable-sort AD.
Near-but-unequal values keep their actual ordering. This is a local directional
test, not a global smoothness predicate for HMC.
"""

import argparse
from copy import copy
from pathlib import Path

import numpy as np

from _rce_wasp18b_p8_check import execute, prepared
from diagnose_rce_wasp18b_p8_initialization import ROOT, pin, read, require


SOURCE = ROOT / "results/rce_wasp18b_p8_temperature_derivatives.json"


def rorr_sides(depths, tangent, weights):
    """Return primal, right derivative, and left derivative in one direction."""
    import jax
    import jax.numpy as jnp
    from exojax.opacity.ckd.mixing import _mix_two

    weights = weights / jnp.sum(weights)
    inputs, slopes = (jnp.moveaxis(value, 2, -1) for value in (depths, tangent))
    mix = jax.vmap(jax.vmap(_mix_two, in_axes=(0, 0, None)), in_axes=(0, 0, None))

    def one_side(a, b, da, db, sign):
        values = (a[:, None] + b[None, :]).ravel()
        derivative = (da[:, None] + db[None, :]).ravel()
        order = jnp.lexsort((sign * derivative, values))
        probabilities = (weights[:, None] * weights[None, :]).ravel()[order]
        derivative = derivative[order]
        zero = jnp.zeros(1, dtype=weights.dtype)
        cdf = jnp.r_[zero, jnp.cumsum(probabilities)]
        edges = jnp.r_[zero, jnp.cumsum(weights)]
        area = jnp.r_[zero, jnp.cumsum(probabilities * (derivative - derivative[0]))]
        upper = jnp.clip(jnp.searchsorted(cdf, edges), 1, cdf.size-1)
        lower = upper-1
        nearest = jnp.where(edges-cdf[lower] <= cdf[upper]-edges, lower, upper)
        at_edges = jnp.where(jnp.abs(edges-cdf[nearest]) <= 4*jnp.finfo(weights.dtype).eps,
                             area[nearest], jnp.interp(edges, cdf, area))
        return derivative[0] + jnp.diff(at_edges)/weights

    side = jax.vmap(jax.vmap(one_side, in_axes=(0, 0, 0, 0, None)),
                    in_axes=(0, 0, 0, 0, None))

    def add(carry, pair):
        a, right, left = carry
        b, db = pair
        return (mix(a, b, weights), side(a, b, right, db, 1.),
                side(a, b, left, db, -1.)), None

    result, _ = jax.lax.scan(add, (inputs[0], slopes[0], slopes[0]), (inputs[1:], slopes[1:]))
    return tuple(jnp.moveaxis(value, -1, 1) for value in result)


def run(args, report, save):
    saved = read(SOURCE)
    require(saved["status"] == "complete" and saved["temperature_checks_passed"], "Unchecked temperature derivatives")
    for entry in saved["inputs"]:
        require(pin(entry["path"])["sha256"] == entry["sha256"], "Derivative source changed")
    with prepared(report) as (column, context, original):
        import jax
        import jax.numpy as jnp
        from _rce_wasp18b import continuum_optical_depth
        from _rce_wasp18b_branches import species_depths
        from exojax.opacity.ckd.mixing import mix_ckd_rorr
        from rce_wasp18b_validation import serializable

        def inspect(u, p, du, dp):
            depths, ddepths = jax.jvp(lambda x, y: species_depths(column, x, y), (u, p), (du, dp))
            mixed, right, left = rorr_sides(depths, ddepths, column.g_weights)
            actual, stable = jax.jvp(lambda x: mix_ckd_rorr(x, column.g_weights), (depths,), (ddepths,))

            def radiation(x, parameters, molecular):
                temperature = jnp.exp(x)
                chemistry = column.chemistry(temperature, parameters[0], parameters[1])
                local = copy(column)

                def optical_depth(t, chemistry, *, resolved=False, resolved_tables=None):
                    if resolved or resolved_tables is not None:
                        raise ValueError("The RORR diagnostic requires broadband transfer")
                    continuum = continuum_optical_depth(column.band_nodes.ravel(), t,
                        column.pressure, column.boundaries, chemistry, column.chemistry.species,
                        column.settings.gravity_cgs, column.cia).reshape((t.size,) + column.band_nodes.shape)
                    depth = molecular + jnp.sum(continuum * column.band_weights, axis=-1)[:, None, :]
                    return jnp.where(jnp.isfinite(depth) & (depth >= 0), depth, jnp.nan)

                local.optical_depth = optical_depth
                return local.net_flux(temperature[:-1], temperature[-1], parameters, chemistry)

            net, linear = jax.linearize(radiation, u, p, mixed)
            derivatives = jax.lax.map(lambda d: linear(du, dp, d), jnp.stack((stable, right, left)))
            return dict(net=net, radiative_derivatives=derivatives,
                        mixed_primal_error=jnp.max(jnp.abs(actual-mixed)),
                        depth_side_difference=jnp.max(jnp.abs(right-left)))

        inspect_fn = context.bind(inspect, column)
        report["status"] = "running"
        directions = np.r_[np.eye(3), [[.4, -.3, .2], [-.2, .5, .3]]]
        for row in saved["runs"]:
            state = row["state"]
            t = np.r_[state["temperature"], state["bottom_temperature"]]
            p = np.asarray(row["case"]["parameters"])
            response = np.asarray(row["log_temperature_response"])
            matrix = np.asarray(row["residual_jacobian"])
            radiative = np.r_[True, ~np.asarray(state["convective_mask"])]
            item = dict(case=row["case"], directions=[])
            report["runs"].append(item)
            for direction in directions:
                measured = serializable(jax.block_until_ready(inspect_fn(
                    jnp.log(jnp.asarray(t)), jnp.asarray(p), jnp.asarray(response @ direction), jnp.asarray(direction))))
                require(measured["mixed_primal_error"] == 0., "RORR primal changed")
                require(np.max(np.abs(np.asarray(measured["net"])-state["radiative_flux"])) < 1e-3,
                        "Independent radiation does not reproduce the root")
                derivatives = np.asarray(measured["radiative_derivatives"])
                require(np.all(np.isfinite(derivatives)), "Nonfinite one-sided response")
                scale = max(1., float(np.max(np.abs(matrix[radiative, t.size:] @ direction)))
                            * column.solver_options["flux_atol"])
                difference = float(np.max(np.abs(derivatives[1:, radiative]-derivatives[0, radiative])))
                item["directions"].append(dict(direction=direction.tolist(), **measured,
                    side_difference_over_fixed_temperature_forcing=difference/scale))
                print(f"{row['case']['name']} direction={direction.tolist()} side difference={difference/scale:.6g}", flush=True)
                save()
        report.update(status="complete", scope="Five local directions at two roots; no global certificate")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    execute(args, "exojax.p8-rorr-sided-derivatives/1", run, [__file__, SOURCE])
