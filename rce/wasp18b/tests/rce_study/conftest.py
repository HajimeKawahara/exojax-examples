"""Run optional experiment checks with the study tools outside the library."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/rce"))


@pytest.fixture
def linear_trajectory(isolated_test_environment):
    """Use the same dense response for the independent tree and selection checks."""
    from physical_nuts import trajectory
    from pilot import experiment

    def run(**overrides):
        point = np.array([.05, -.25, .1])
        sigma, jac = np.full(3, .2), np.eye(3) + .5
        lo, hi = -np.ones(3), np.ones(3)
        plan = experiment(point, lo, hi, np.zeros(3), jac, sigma)
        plan.update(overrides)
        bank = {}

        def measure(p):
            bank[tuple(p)] = jac @ (p - point), jac
            return bank[tuple(p)]

        settings = {k: plan[k] for k in ("warmup", "draws", "step_size", "max_depth",
                                         "target_accept", "inverse_mass")}
        trial = trajectory(measure, plan["observed"], sigma, lo, hi, plan["starts"][0],
                           seed=plan["seeds"][0], **settings)
        return plan, trial, bank

    return run
