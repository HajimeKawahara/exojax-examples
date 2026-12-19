"""Add bounded thermal recovery after both original deterministic seeds fail."""

import numpy as np

from _rce_wasp18b_p8_model import FIELDS, PreparedPreflightModel
from _rce_wasp18b_p8_thermal import PreparedThermalSeed


def latest_stalled(stages):
    """Find a failed fixed-mask solve, skipping roots with wrong complementarity."""
    from exojax.atm.rce_device import RceStatus

    eligible = (RceStatus.MAX_ITERATIONS, RceStatus.LINE_SEARCH_FAILED, RceStatus.DOMAIN_STEP_FAILED)
    for stage in reversed(stages):
        state = stage["state"]
        residual = np.asarray(state["scaled_residual"], dtype=float)
        if (state["status"] in eligible and state["domain_valid"] and state["physics_valid"]
                and np.all(np.isfinite(residual)) and np.max(np.abs(residual)) > 1.):
            return stage
    return None


class PreparedThermalPreflightModel(PreparedPreflightModel):
    """Preserve successful direct evaluations and repair failures at the same point.

    Each prescribed seed has at most two recovery phases, each with at most 70
    thermal evaluations and six native stages. A thermal candidate is only an
    initial state; the native solver alone can return a converged equilibrium.
    No failed state or previous evaluation is transported to another point.
    """

    def __init__(self, column, context, original):
        from _rce_wasp18b_deferred_mask import DeferredMaskContinuation

        super().__init__(column, context, original)
        self.thermal = PreparedThermalSeed(column, context, constrained=True)
        # Reuse the identical compiled native solve; only host mask timing differs.
        self.repair_solver = DeferredMaskContinuation.__new__(DeferredMaskContinuation)
        for name in ("column", "max_stages", "initial_state", "solve", "compile_seconds"):
            setattr(self.repair_solver, name, getattr(self.solver, name))
        self.repair_solver.solver_options = dict(self.solver.solver_options)

    def repair_attempt(self, parameters, attempt, save):
        """Repair one recorded seed attempt; return None when native RCE still fails."""
        import jax.numpy as jnp
        from exojax.atm.rce_device import DeviceRceResult, RceStatus
        from rce_wasp18b_validation import serializable

        stages = attempt["stages"]
        original_seed = self.repair_solver.initial_state
        seen = set()
        attempt["repairs"] = []
        try:
            for phase in range(2):
                stalled = latest_stalled(stages)
                source = stalled if stalled is not None else stages[-1]
                if not (source["state"]["domain_valid"] and source["state"]["physics_valid"]):
                    break
                state = DeviceRceResult(**{k: jnp.asarray(v) for k, v in source["state"].items()})
                if stalled is None and int(state.status) != RceStatus.MAX_ACTIVE_SET_ITERATIONS:
                    break
                key = tuple(tuple(np.asarray(getattr(state, field)).reshape(-1).tolist()) for field in FIELDS)
                if key in seen:
                    attempt["repair_stop_reason"] = "repeated_failed_seed"
                    break
                seen.add(key)
                row = dict(phase=phase, source_state=serializable(state._asdict()),
                           source_stage_index=source["index"], thermal={}, stages=[])
                attempt["repairs"].append(row)
                save()
                if stalled is None:
                    row["kind"] = "native_mask_extension"
                    initial = tuple(getattr(state, field) for field in FIELDS)
                else:
                    row["kind"] = "thermal_seed"
                    candidate = self.thermal.run(parameters, state, row["thermal"], save)
                    initial = candidate.initial_state
                self.repair_solver.initial_state = initial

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

    def solve(self, parameters, record, save):
        from rce_wasp18b_validation import serializable

        try:
            return super().solve(parameters, record, save)
        except FloatingPointError:
            pass
        for attempt in record["attempts"]:
            state = self.repair_attempt(parameters, attempt, save)
            if state is not None:
                record.update(state=serializable(state._asdict()), repair_seed_case=attempt["seed_case"])
                save()
                return state
        raise FloatingPointError("Direct and bounded thermal attempts failed inside the study box")
