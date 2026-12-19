"""Prepare a bounded thermal seed at the same parameters as a failed solve."""

from dataclasses import dataclass

import numpy as np

from diagnose_rce_wasp18b_p8_relaxation import relax
from diagnose_rce_wasp18b_p8_merit import residual_transform
from _rce_wasp18b_p8_constrained_relaxation import mixed_heating_transform, relax_constrained


class _StopRelaxation(Exception):
    pass


@dataclass(frozen=True)
class ThermalSeed:
    initial_state: tuple
    stop_reason: str
    evaluations: int
    fixed_mask_root: bool


def radiative_failure(state, stability_atol):
    """Require a finite, stable radiative state; never drop an active constraint."""
    return bool(not state.converged and state.domain_valid and state.physics_valid
                and not np.any(state.convective_mask)
                and np.all(np.isfinite(state.scaled_residual))
                and np.all(np.isfinite(state.stability_residual))
                and np.max(state.stability_residual) <= stability_atol)


class PreparedThermalSeed:
    """Reuse the verified cooling iteration; native RCE must accept the result.

    This host fallback has no previous-point state. It only prepares a new
    explicit seed at the supplied parameters. Radiative trials stop when they
    require convection. Opt-in constrained trials retain the supplied entropy
    equations until the native solver checks the resulting mask and transport.
    """

    def __init__(self, column, context, *, constrained=False):
        import jax.numpy as jnp
        from exojax.atm.rce_device import _dense_jacobian, _scaled_residual

        self.column = column
        self.constrained = constrained
        self.flux_atol = column.solver_options["flux_atol"]
        self.stability_atol = column.solver_options["stability_atol"]
        if column.solver_options.get("flux_rtol", 0.) != 0.:
            raise ValueError("This P8 fallback requires the fixed absolute flux tolerance.")
        def evaluate(u, parameters, mask):
            t = jnp.exp(u)
            value = column.evaluate(t[:-1], t[-1], parameters)
            return _scaled_residual(value, mask, column.internal_flux,
                                    self.flux_atol, self.stability_atol), value

        def linearize(u, parameters, mask):
            return _dense_jacobian(lambda x: evaluate(x, parameters, mask)[0], u, "sequential")

        self.evaluate = context.bind(evaluate, column)
        self.linearize = context.bind(linearize, column)

    def run(self, parameters, state, record, checkpoint, *, max_evaluations=70):
        import jax
        import jax.numpy as jnp

        finite_failure = bool(not state.converged and state.domain_valid and state.physics_valid
            and np.all(np.isfinite(state.scaled_residual))
            and np.all(np.isfinite(state.stability_residual)))
        if not (finite_failure if self.constrained else radiative_failure(state, self.stability_atol)):
            raise ValueError("Require a finite stable radiative failure at the same parameters.")
        if (not isinstance(max_evaluations, (int, np.integer))
                or isinstance(max_evaluations, bool) or max_evaluations < 1):
            raise ValueError("max_evaluations must be a positive integer.")
        parameters = jnp.asarray(parameters)
        mask = jnp.asarray(state.convective_mask)
        has_constraints = bool(np.any(mask))
        origin = np.asarray(jnp.log(jnp.r_[state.temperature, state.bottom_temperature]))
        lower, upper = np.log(self.column.temperature_range)
        transform = mixed_heating_transform(mask) if has_constraints else residual_transform(origin.size, "heating")
        scale = max(1., float(np.max(np.abs(transform @ np.asarray(state.scaled_residual)))))
        record.update(parameters=np.asarray(parameters).tolist(), fixed_convective_mask=np.asarray(mask).tolist(),
                      constrained=self.constrained, evaluations=[], accepted=[], trials=[])
        cache, accepted = {}, {}

        def fun(x):
            checkpoint()
            u = origin + .05 * x
            t = jnp.exp(jnp.asarray(u))
            domain = bool(self.column.temperature_valid(t[:-1], t[-1], parameters))
            f, c = (jax.block_until_ready(self.evaluate(jnp.asarray(u), parameters, mask))
                    if domain else (np.full(u.size, np.nan), None))
            f = np.asarray(f)
            valid = bool(domain and c.physics_valid and np.all(np.isfinite(f))
                         and np.all(np.isfinite(c.stability_excess)))
            cache.update(x=x.copy(), u=u, residual=f, column=c, valid=valid)
            record["evaluations"].append(dict(temperature_K=np.asarray(t).tolist(),
                physics_valid=valid, max_scaled_residual=float(np.max(np.abs(f))) if valid else None))
            if len(record["evaluations"]) == 1:
                if not valid or np.max(np.abs(f - np.asarray(state.scaled_residual))) > .01:
                    raise ValueError("The supplied failed state does not match these parameters.")
            checkpoint()
            return transform @ f / scale if valid else np.full(u.size, np.nan)

        def jac(x):
            checkpoint()
            if not cache["valid"] or not np.array_equal(x, cache["x"]):
                raise ValueError("Invalid accepted thermal iterate.")
            accepted.update(cache)
            f, c = cache["residual"], cache["column"]
            record["accepted"].append(dict(evaluation=len(record["evaluations"]) - 1,
                max_scaled_residual=float(np.max(np.abs(f)))))
            checkpoint()
            if not has_constraints and np.max(c.stability_excess) > self.stability_atol:
                raise _StopRelaxation("convection_required")
            if np.max(np.abs(f)) <= 1.:
                raise _StopRelaxation("fixed_mask_root")
            matrix = np.asarray(jax.block_until_ready(self.linearize(jnp.asarray(cache["u"]), parameters, mask)))
            if not np.all(np.isfinite(matrix)):
                raise ValueError("Nonfinite thermal Jacobian.")
            return .05 * (transform @ matrix) / scale

        reason = "evaluation_budget_exhausted"
        try:
            optimizer = relax_constrained if has_constraints else relax
            extra = dict(dependent=np.flatnonzero(mask) + 1) if has_constraints else {}
            fitted = optimizer(fun, np.zeros(origin.size), jac=jac,
                bounds=((lower - origin) / .05, (upper - origin) / .05),
                max_nfev=max_evaluations, trace=record["trials"], **extra)
            reason = fitted.message
        except _StopRelaxation as error:
            reason = str(error)
        if not accepted:
            raise ValueError("Thermal relaxation produced no accepted seed.")
        t = jnp.exp(jnp.asarray(accepted["u"]))
        if not has_constraints:
            mask = jnp.asarray(accepted["column"].stability_excess > self.stability_atol)
        record.update(stop_reason=reason, candidate_temperature_K=np.asarray(t).tolist(),
                      candidate_convective_mask=np.asarray(mask).tolist(),
                      fixed_mask_root=reason == "fixed_mask_root")
        checkpoint()
        return ThermalSeed((t[:-1], t[-1], mask), reason, len(record["evaluations"]),
                           reason == "fixed_mask_root")
