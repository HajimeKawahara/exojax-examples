"""Continue unfinished fixed-mask Newton solves before changing the mask."""

import jax.numpy as jnp
import numpy as np

from _rce_wasp18b_continuation import ContinuationResult, PreparedMaskContinuation
from exojax.atm.rce_device import RceStatus


class DeferredMaskContinuation(PreparedMaskContinuation):
    """Keep the mask after MAX_ITERATIONS, including across checkpoints.

    Domain and line-search failures may still request convection, as in the
    original caller. A radiative subproblem can lie outside the temperature
    domain even when a valid convective equilibrium exists. Native convergence
    and all physical acceptance tests remain unchanged.
    """

    def run(self, parameters, on_stage=None):
        original_seed, budget = self.initial_state, self.max_stages
        stages, previous_inputs = [], []
        stop = "stage_budget_exhausted"
        self.max_stages = 1
        try:
            for index in range(budget):
                previous_inputs.append(tuple(np.asarray(value).copy() for value in self.initial_state))
                returned = super().run(parameters)
                state = returned.state
                stage = dict(returned.stages[0], index=index)
                if int(state.status) == RceStatus.MAX_ITERATIONS:
                    stage["next_convective_mask"] = np.asarray(state.convective_mask).tolist()
                    stage["mask_update_deferred"] = True
                stages.append(stage)
                if on_stage is not None:
                    on_stage(stage)
                if returned.stop_reason != "stage_budget_exhausted":
                    stop = returned.stop_reason
                    break
                self.initial_state = (state.temperature, state.bottom_temperature,
                                      jnp.asarray(stage["next_convective_mask"]))
                if any(all(np.array_equal(value, previous) for value, previous in
                           zip(self.initial_state, earlier)) for earlier in previous_inputs):
                    stop = "repeated_failed_state"
                    break
            return ContinuationResult(state, tuple(stages), stop)
        finally:
            self.initial_state, self.max_stages = original_seed, budget
