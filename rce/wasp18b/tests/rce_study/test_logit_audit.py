"""A finite NUTS proposal may round to the lower bound in physical coordinates."""

from unittest.mock import patch

import numpy as np
import pytest

import nuts
import selection
import trajectory_audit
from logit_audit import offset_view
from physical_nuts import trajectory


@pytest.mark.usefixtures("isolated_test_environment")
def test_lower_endpoint_keeps_its_logit_weight():
    point = [0., .7, -.5*np.log(10)]
    lo, hi = np.array([-1., .2, -np.log(10)]), np.array([1., 1.2, 0.])
    plan = dict(lower=lo, upper=hi, observed=[0., 0.], sigma=[1., 1.], warmup=0, draws=1,
                step_size=.48, max_depth=8, inverse_mass=np.diag([.05, 1400., .001]), target_accept=.85)
    bank, positions = {}, []
    callback = nuts.io_callback

    def capture(report, result_type, z, *args, **kwargs):
        def observe(position, *fields):
            positions.append(np.array(position))
            return report(position, *fields)
        return callback(observe, result_type, z, *args, **kwargs)

    def measure(p):
        bank[tuple(p)] = np.array([.1*p[1], p[0]]), np.array([[0., .1, 0.], [1., 0., 0.]])
        return bank[tuple(p)]

    with patch.object(nuts, "io_callback", capture):
        run = trajectory(measure, initial=point, seed=46, **plan)
    plan.update(starts=[point], seeds=[46])
    assert run["visited"][1][1] == .2 and positions[1][1] < -40.
    with np.errstate(divide="ignore", invalid="ignore"), pytest.raises(ValueError, match="Nonfinite proposal weight"):
        selection.check(plan, 0, run, bank)
    adjusted, shifted, pairs = offset_view(plan, run, bank, positions)
    assert 0. < shifted["visited"][1][1] < 1.e-17 and len(pairs) == 2
    assert bank[tuple(run["visited"][1])] is pairs[tuple(shifted["visited"][1])]
    assert (lo[1], hi[1], run["visited"][1][1]) == (.2, 1.2, .2)
    tree, = trajectory_audit.check(adjusted, 0, shifted, pairs)
    result = selection.check(adjusted, 0, shifted, pairs)
    assert tree["turned"]
    assert tree["retained"] == result["checks"][0]["retained"] == 0
    assert tree["reverse_error"] < 1.e-12 and 0. < tree["acceptance"] < 1.e-20

    positions[1][0] += .01
    with pytest.raises(ValueError, match="physical requests"):
        offset_view(plan, run, bank, positions)
    with pytest.raises(ValueError, match="C/O interval"):
        offset_view(adjusted, run, bank, positions)
