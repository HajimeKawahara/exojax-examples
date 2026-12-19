"""Explicit, anchored branch continuation for bounded host preflight checks.

The temperature guards define a conservative local tracking neighborhood,
not physical branch support or a prior. A failure remains an evaluation error.
Native convection is free to change; a convective mask is not a branch label.
"""

from time import perf_counter

import numpy as np

from _rce_wasp18b_p8_model import FIELDS, PreparedPreflightModel


def temperature_nodes(state):
    return np.r_[state.temperature, state.bottom_temperature]


class PreparedBranchModel(PreparedPreflightModel):
    """Reuse the existing spectrum/response with one explicitly named branch.

    Every solve starts at the immutable central anchor and traverses a fixed
    straight parameter path. Only independently audited roots advance it.
    No other branch, nearest seed, or previous call is used as a fallback.
    The caller must verify the source report's provenance before construction.
    This host implementation is not a compiled HMC density.
    """

    def __init__(self, column, context, original, source, branch, *, solver=None):
        import jax
        import jax.numpy as jnp
        from _rce_wasp18b_deferred_mask import DeferredMaskContinuation
        from _rce_wasp18b_sensitivity import make_streamed_response
        from exojax.atm.rce_device import DeviceRceResult, _dense_jacobian, _scaled_residual
        from rce_wasp18b_final8_prior import audit_returned

        rows = source["runs"]
        if (source["status"] != "complete" or not source["passed"] or len(rows) != 2
                or len({r["branch"] for r in rows}) != 2
                or branch not in {r["branch"] for r in rows}
                or not all(r["strict_root"] and r["branch_retained"] for r in rows)):
            raise ValueError("Require two certified anchors and an explicit branch name")
        self.column, self.branch = column, branch
        self.lower = np.asarray(original["configuration"]["prior_lower"], dtype=float)
        self.upper = np.asarray(original["configuration"]["prior_upper"], dtype=float)
        self.anchor_parameters = np.array(source["parameters"], dtype=float, copy=True)
        self.anchor_parameters.setflags(write=False)
        self.anchor = DeviceRceResult(**{key: jnp.asarray(value) for key, value in
            next(r for r in rows if r["branch"] == branch)["state"].items()})
        other = next(r for r in rows if r["branch"] != branch)["state"]
        self.anchor_nodes = temperature_nodes(self.anchor)
        self.anchor_nodes.setflags(write=False)
        self.other_nodes = np.r_[other["temperature"], other["bottom_temperature"]]
        self.anchor_separation_K = float(np.max(np.abs(self.anchor_nodes-self.other_nodes)))
        if not np.isfinite(self.anchor_separation_K) or self.anchor_separation_K <= .1:
            raise ValueError("Require distinct finite central anchors")
        # Disjoint balls exclude the known other anchor. Smaller step guards
        # also limit unresolved jumps, but do not prove global branch identity.
        self.anchor_radius_K = .45*self.anchor_separation_K
        self.step_radius_K = .25*self.anchor_separation_K
        self.solver = solver if solver is not None else DeferredMaskContinuation(
            column, jnp.asarray(self.anchor_parameters), max_stages=2)
        self.entropy = jax.jit(column.entropy)
        depth, flux = context.bind(column.optical_depth, column), context.bind(column.fluxes, column)
        self.audit = lambda state, p: audit_returned(
            column, state, p, original["domains"], self.entropy, depth, flux)
        self.response = make_streamed_response(column)
        n = column.nodes.size

        def jacobian(values, mask):
            def residual(x):
                t, p = jnp.exp(x[:n]), x[n:]
                return _scaled_residual(column.evaluate(t[:-1], t[-1], p), mask,
                    column.internal_flux, column.solver_options["flux_atol"],
                    column.solver_options["stability_atol"])
            return _dense_jacobian(residual, values, "sequential")

        self.jacobian = context.bind(jacobian, column)

    def solve(self, parameters, record, save, *, segments=2):
        """Return the target root or raise, preserving all failed path evidence."""
        import jax.numpy as jnp
        from rce_wasp18b_validation import serializable

        p = np.asarray(parameters, dtype=float)
        if (p.shape != (3,) or not np.all(np.isfinite(p))
                or np.any(p < self.lower) or np.any(p > self.upper)):
            raise ValueError("Require three finite parameters inside the unchanged prior")
        if (not isinstance(segments, (int, np.integer)) or isinstance(segments, bool)
                or not 1 <= segments <= 64):
            raise ValueError("Use between 1 and 64 fixed path segments")
        record.update(branch=self.branch, parameters=p.tolist(), segments=int(segments),
                      path=[], target_reached=False, anchor_guard_passed=False)
        initial, state = self.solver.initial_state, self.anchor
        started = perf_counter()
        count = 1 if np.array_equal(p, self.anchor_parameters) else segments
        try:
            for index in range(count):
                target = (p.copy() if index == count-1 else self.anchor_parameters
                          + (index+1)/count*(p-self.anchor_parameters))
                previous = temperature_nodes(state)
                self.solver.initial_state = tuple(getattr(state, field) for field in FIELDS)
                row = dict(index=index, parameters=target.tolist(), stages=[])
                record["path"].append(row)
                save()

                def on_stage(stage):
                    row["stages"].append(serializable(stage))
                    save()

                returned = self.solver.run(jnp.asarray(target), on_stage=on_stage)
                candidate = returned.state
                audit = serializable(self.audit(candidate, jnp.asarray(target)))
                net = np.asarray(audit.get("broadband_flux", {}).get("net", [np.nan]))
                ft = self.column.solver_options["flux_atol"]
                strict = bool(candidate.converged and int(candidate.status) == 0
                    and audit["finite_valid_returned_state"]
                    and np.allclose(net, candidate.radiative_flux, rtol=1e-9, atol=1e-3)
                    and np.max(np.abs(net + candidate.convective_flux - self.column.internal_flux)) <= ft)
                nodes = temperature_nodes(candidate)
                distance = float(np.max(np.abs(nodes-self.anchor_nodes)))
                shift = float(np.max(np.abs(nodes-previous)))
                guarded = bool(np.all(np.isfinite(nodes))
                    and distance < self.anchor_radius_K and shift < self.step_radius_K)
                margin = np.where(candidate.convective_mask, np.asarray(candidate.convective_flux)[1:]/ft,
                    -np.asarray(candidate.stability_residual)/self.column.solver_options["stability_atol"])
                row.update(state=serializable(candidate._asdict()), audit=audit, strict_root=strict,
                    anchor_guard_passed=guarded, anchor_distance_K=serializable(distance),
                    step_temperature_change_K=serializable(shift),
                    minimum_complementarity_margin=serializable(float(np.min(margin))),
                    native_stop_reason=returned.stop_reason,
                    same_mask_as_anchor=bool(np.array_equal(candidate.convective_mask, self.anchor.convective_mask)))
                if not (strict and guarded):
                    record["stop_reason"] = "native_or_audit_failure" if not strict else "local_tracking_guard"
                    save()
                    raise FloatingPointError(record["stop_reason"] + "; physical branch support is undetermined")
                state = candidate
                save()
            record.update(state=serializable(state._asdict()), target_reached=True,
                          anchor_guard_passed=True, stop_reason="converged")
            return state
        finally:
            self.solver.initial_state = initial
            record["seconds"] = perf_counter()-started
            save()
