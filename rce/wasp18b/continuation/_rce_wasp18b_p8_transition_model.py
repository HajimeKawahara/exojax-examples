"""Relax a diagnosed mask transition before returning to native Newton steps."""

import numpy as np

from _rce_wasp18b_p8_model import FIELDS
from _rce_wasp18b_p8_repaired_model import PreparedThermalPreflightModel, latest_stalled


def transition_seed(stage, column):
    """Recompute mask-dependent diagnostics; this is an input, never a root.

    Radiation and entropy at fixed temperatures do not depend on the active
    mask. The first thermal evaluation independently rechecks these residuals
    against the full physical column at the same parameters.
    """
    import jax.numpy as jnp
    from exojax.atm.rce_device import ColumnEvaluation, DeviceRceResult, RceStatus, _scaled_residual

    saved = stage["state"]
    if (saved["status"] != RceStatus.MAX_ACTIVE_SET_ITERATIONS
            or saved["converged"] or not (saved["domain_valid"] and saved["physics_valid"])
            or not np.all(np.isfinite(saved["scaled_residual"]))
            or np.max(np.abs(saved["scaled_residual"])) > 1.):
        return None
    options, flux = column.solver_options, column.internal_flux
    tolerance = options["flux_atol"] + options.get("flux_rtol", 0.) * abs(flux)
    mask = np.asarray(saved["convective_mask"], dtype=bool)
    next_mask = np.where(mask, flux - np.asarray(saved["radiative_flux"])[1:] >= -tolerance,
                         np.asarray(saved["stability_residual"]) > options["stability_atol"])
    if not np.array_equal(next_mask, stage["next_convective_mask"]):
        raise ValueError("Recorded mask transition differs from native complementarity.")
    if np.array_equal(next_mask, mask):
        return None
    state = DeviceRceResult(**{k: jnp.asarray(v) for k, v in saved.items()})
    evaluation = ColumnEvaluation(state.radiative_flux, state.stability_residual,
                                  state.physics_valid, state.physics_status)
    next_mask = jnp.asarray(next_mask)
    convection = jnp.r_[jnp.zeros(1), jnp.where(next_mask, flux - state.radiative_flux[1:], 0.)]
    return state._replace(convective_mask=next_mask, convective_flux=convection,
        flux_residual=state.radiative_flux + convection - flux,
        scaled_residual=_scaled_residual(evaluation, next_mask, flux, tolerance, options["stability_atol"]),
        converged=jnp.asarray(False))


class PreparedTransitionPreflightModel(PreparedThermalPreflightModel):
    """Keep the same direct policy and bounds, including two recovery phases."""

    def repair_attempt(self, parameters, attempt, save):
        import jax.numpy as jnp
        from exojax.atm.rce_device import DeviceRceResult, RceStatus
        from rce_wasp18b_validation import serializable

        stages = attempt["stages"]
        original_seed = self.repair_solver.initial_state
        seen = set()
        attempt["repairs"] = []
        try:
            for phase in range(2):
                source = stages[-1]
                state = transition_seed(source, self.column)
                kind = "mask_transition_thermal"
                if state is None:
                    source = latest_stalled(stages)
                    if source is None:
                        break
                    state = DeviceRceResult(**{k: jnp.asarray(v) for k, v in source["state"].items()})
                    kind = "thermal_seed"
                key = tuple(tuple(np.asarray(getattr(state, field)).reshape(-1).tolist()) for field in FIELDS)
                if key in seen:
                    attempt["repair_stop_reason"] = "repeated_failed_seed"
                    break
                seen.add(key)
                row = dict(phase=phase, kind=kind, source_state=serializable(state._asdict()),
                    source_native_state=source["state"], source_stage_index=source["index"],
                    source_is_thermal_input=True, thermal={}, stages=[])
                attempt["repairs"].append(row)
                save()
                candidate = self.thermal.run(parameters, state, row["thermal"], save)
                self.repair_solver.initial_state = candidate.initial_state

                def on_stage(stage):
                    row["stages"].append(serializable(stage))
                    print(f"repair phase={phase} stage={stage['index']} {stage['status_name']}", flush=True)
                    save()

                returned = self.repair_solver.run(parameters, on_stage=on_stage)
                row.update(state=serializable(returned.state._asdict()), stop_reason=returned.stop_reason)
                save()
                if (bool(returned.state.converged) and int(returned.state.status) == RceStatus.CONVERGED
                        and bool(returned.state.domain_valid and returned.state.physics_valid)):
                    return returned.state
                stages = row["stages"]
            return None
        finally:
            self.repair_solver.initial_state = original_seed
