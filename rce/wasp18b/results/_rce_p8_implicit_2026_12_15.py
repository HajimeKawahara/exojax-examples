"""Reuse only the local log-temperature action while solving the linear system.

For a fixed pressure grid the entropy and opacity of row i depend on T[i].
The transport through other rows, including the slope limiter, is recomputed
by the original directional transfer. At the end, recompute each accepted
joint action from scratch and replay convergence with those three results.
"""

import gc
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

import measure_rce_p8_krylov_2026_12_15 as base
from preflight_rce_wasp18b_p8_opacity_completion import require, verify


def prepare(factory, column, context, views, split):
    n = len(column.nodes)
    local, forcing = {}, []
    anchor = None

    def bind(function, target):
        full = context.bind(function, target)

        def action(values, direction):
            if len(forcing) != 3:
                return full(values, direction)
            if full not in local:
                test = jnp.concatenate((jnp.ones(n), jnp.zeros(3)))
                local[full] = jax.block_until_ready(full(values, test))
            state, delta, valid = local[full]
            ds, da, dr, di = delta
            require(ds.shape == (n,) and da.shape[0] == dr.shape[0] == n-1,
                    "Changed entropy or opacity rows")
            v = direction[:n]
            return state, (ds*v, da*v[:-1, None, None], dr*v[:-1, None, None], jnp.zeros_like(di)), valid

        return action

    full = factory(column, SimpleNamespace(bind=bind), views, split)

    def action(values, direction):
        nonlocal anchor
        if not forcing:
            anchor = values.copy()
        require(np.array_equal(values, anchor), "Changed linearization")
        if len(forcing) < 3:
            require(np.array_equal(direction, np.r_[np.zeros(n), np.eye(3)[len(forcing)]]),
                    "Measure each parameter before solving")
            q, derivative, valid = full(values, direction)
            forcing.append(derivative)
            return q, derivative, valid
        q, derivative, valid = full(values, np.r_[direction[:n], np.zeros(3)])
        return q, derivative + np.column_stack(forcing)@direction[n:], valid

    def direct(values, directions):
        require(np.array_equal(values, anchor) and local and len(forcing) == 3,
                "Unpaired linearization")
        local.clear()
        forcing.clear()
        gc.collect()
        for vector in directions:
            yield full(values, vector)

    return action, direct


def validate(a, report):
    """Use the unaccelerated action in the stopping test on every axis."""
    row = report["points"][0]
    x, q = (np.asarray(row["path"][-1][k]) for k in ("x", "q"))
    t, mask = np.exp(x), np.asarray(row["mask"])
    with np.load(verify(report["measurements"])) as data:
        dx, vectors = data["log_temperature_response"], data["directions"]
        b, actions = data["forcing"], data["tangents"][3:]
    with np.load(verify(report["direct_measurements"])) as data:
        require(np.array_equal(data["values"], np.r_[x, row["parameters"]])
                and np.array_equal(data["directions"], np.c_[dx.T, np.eye(3)])
                and data["valid"].shape == (3,) and data["valid"].all()
                and data["primals"].shape == (3, len(q))
                and np.max(abs(data["primals"]-q)) < .001, "Invalid direct JVPs")
        exact = data["tangents"]
    index = 0
    comparisons = []

    def replay(v, axis):
        nonlocal index
        require(np.array_equal(vectors[index+3], np.r_[v, np.eye(3)[axis]]), "Changed joint trial")
        d = actions[index]
        if report["iterations"][index]["passed"]:
            require(np.array_equal(v, dx[:, axis]) and axis == len(comparisons), "Different accepted trial")
            scale = 1.e-4+1.e-10*np.max(abs(b[:, axis]))
            comparisons.append(float(np.max(abs(d-exact[axis]))/scale))
            d = exact[axis]
        index += 1
        return base.active(q, mask, d)

    result, history = base.response.implicit(t, base.active(q, mask, a.jac), base.active(q, mask, b), replay)
    require(index == len(actions) and np.array_equal(result, dx) and len(comparisons) == 3
            and all(0. <= s <= 1. for s in comparisons), "Direct and factored actions disagree")
    return dict(normalized_errors=comparisons, accepted=[r for r in history if r["passed"]])


def checked(original):
    def measure(a, phys, args, report):
        factory = base.joint.prepare_split
        inputs = (phys.column, phys.context, phys.views, phys.physics.engine.split)
        action, direct = prepare(factory, *inputs)

        def same(*args):
            require(all(x is y for x, y in zip(args, inputs, strict=True)), "Different column")
            return action

        with patch.object(base.joint, "prepare_split", same):
            original(a, phys, args, report)
        require(base.joint.prepare_split is factory, "Unrestored joint JVP")
        row = report["points"][0]
        values = np.r_[row["path"][-1]["x"], row["parameters"]]
        with np.load(verify(report["measurements"])) as data:
            directions = np.c_[data["log_temperature_response"].T, np.eye(3)]
        primals, tangents, flags = [], [], []
        for i, (q, tangent, valid) in enumerate(direct(values, directions)):
            primals.append(q)
            tangents.append(tangent)
            flags.append(valid)
            phys.checkpoint(f"direct_response_{i}")
        report["direct_measurements"] = base.dense.arrays(args, "_direct", values=values,
                directions=directions, primals=primals, tangents=tangents, valid=flags)
        report["direct_checks"] = validate(a, report)
        phys.checkpoint("direct_responses_verified")

    return measure
