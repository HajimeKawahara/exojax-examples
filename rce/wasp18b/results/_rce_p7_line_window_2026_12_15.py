"""Retain validated Hermite endpoints for the duration of one P7 experiment."""

from copy import copy
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

import _rce_p7_shared_2026_12_15 as shared
import line_window
from preflight_rce_wasp18b_p8_opacity_completion import require


class ResidentPlan:
    """Expose the same chunks and leave the full streaming path available."""

    def __init__(self, plan, state):
        self.original, self.state = plan, state
        self.chunks, self.prediction = plan.chunks, plan.prediction
        self.provenance = dict(plan.provenance, all_chunk_coefficients_verified=False)

    def top_flux(self, column, t, bottom, p, gas):
        state = self.state
        if state.mode == "hit":
            require(len(state.cache) == len(self.chunks)
                    and line_window.covers(state.inverse, state.lower, [t]), "Invalid cached spectrum")
            for nu, star, pairs in state.cache:
                tables = {k: line_window.expand(table, state.local) for k, table in pairs.items()}
                self._calculate(nu, star, tables, t, bottom, p, gas)
                del tables
            self.provenance["all_chunk_coefficients_verified"] = True
            return

        cache = []
        source = copy(self.original)
        source.provenance = dict(self.provenance)

        def collect(nu, star, tables, *args):
            if state.mode == "load":
                selected = {}
                for name, (inverse, values, slopes, floor) in tables.items():
                    if state.inverse is None:
                        state.inverse = np.array(inverse, copy=True)
                        state.lower = line_window.intervals(state.inverse, t)
                        state.index = jnp.asarray(state.lower)
                        state.start = int(min(state.lower))
                        state.stop = int(max(state.lower))+2
                        state.local = state.index-state.start
                    require(np.array_equal(inverse, state.inverse)
                            and values.shape == slopes.shape == (len(t), len(inverse), len(nu))
                            and values.dtype == slopes.dtype == np.float64, "Inconsistent opacity grid")
                    pairs = tuple(line_window.select(x, state.index) for x in (values, slopes))
                    selected[name] = (inverse[state.start:state.stop], *pairs, floor)
                cache.append(jax.block_until_ready((nu, star, selected)))
            return self._calculate(nu, star, tables, *args)

        source._column, source._calculate = column, collect
        source.top_flux(column, t, bottom, p, gas)
        require(source.provenance["all_chunk_coefficients_verified"], "Incomplete table checks")
        if state.mode == "load":
            require(len(cache) == len(self.chunks), "Missing opacity chunk")
            state.cache = tuple(cache)
            state.size = sum(x.nbytes if hasattr(x, "nbytes") else np.asarray(x).nbytes
                             for x in jax.tree.leaves(state.cache))
        self.provenance["all_chunk_coefficients_verified"] = True


def prepare(column, workers=1):
    """Return a serial batch evaluator tied to one immutable column."""
    local = copy(column)
    state = SimpleNamespace(inverse=None, lower=None, size=0, cache=None, mode=None)
    local.resolved_stream = ResidentPlan(column.resolved_stream, state)
    run = shared.prepare(local, workers)

    def evaluate(temperatures, parameters, derivatives, on_chunk):
        values = np.asarray(temperatures)
        require(jax.config.x64_enabled and values.ndim == 2 and len(values) and values.shape[1] == 33
                and values.dtype == np.float64, "Expected P7 nodes in float64")
        if state.cache is None:
            state.mode = "load"
        elif line_window.covers(state.inverse, state.lower, values[:, :-1]):
            state.mode = "hit"
        else:
            state.mode = "stream"
        f, j, details = run(temperatures, parameters, derivatives, on_chunk)
        return f, j, dict(details, mode=state.mode, retained_bytes=int(state.size),
                          lower_indices=state.lower.tolist(), inverse=state.inverse.tolist())

    return evaluate
