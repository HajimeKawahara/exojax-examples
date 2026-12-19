"""Use exact keys even when the bounded transform changes a final bit."""

import numpy as np
import pytest

from pilot import advance, experiment
from trajectory_audit import check
from trajectory_prefix import replay_both


@pytest.mark.usefixtures("isolated_test_environment")
def test_nominal_metric_and_pending_positions():
    lo, hi, p = -np.ones(3), np.ones(3), np.array([.05, -.25, .1])
    f, j, s = np.arange(1., 5.), np.eye(4, 3), np.array([1., 2., 3., 4.])
    plan = experiment(p, lo, hi, f, j, s)
    u = (p-lo)/(hi-lo)
    w = u*(1-u)
    metric = np.diag(1./((2*w/s[:3])**2 + 2*w))
    np.testing.assert_allclose(plan["inverse_mass"], metric)
    np.testing.assert_array_equal(plan["observed"], f + np.random.default_rng(20261014).normal(size=4)*s)
    first = advance(plan, {}, 0)
    key = np.asarray(first["requested"])
    near = key.copy()
    near[0] = np.nextafter(key[0], 1.)
    pair = f + j@(key-p), j
    assert advance(plan, {tuple(near): pair}, 0) == first
    bank = {tuple(key): pair}
    second = advance(plan, bank, 0)
    assert second["status"] == "pending" and second["visited"] == [key.tolist()]
    assert advance(plan, bank, 0) == second
    assert advance(plan, bank, 1)["visited"] == []
    with pytest.raises(ValueError, match="calibration"):
        experiment(p, lo, hi, f, j, -s)


def test_dense_tree_replay_detects_an_incorrect_gradient(linear_trajectory):
    plan, run, bank = linear_trajectory()
    result = check(plan, 0, run, bank)
    assert len(result) == 3 and all(r["reverse_error"] < 1.e-10 for r in result)
    assert any(r["turned"] for r in result)
    first = tuple(run["visited"][0])
    prediction, jac = bank[first]
    bank[first] = prediction, jac*1.1
    with pytest.raises(ValueError, match="Mismatch"):
        check(plan, 0, run, bank)


def test_extend_unequal_trees_preserves_pilot_and_every_leaf():
    old = [dict(status="complete", visited=list(range(n)),
                events=[dict(event="draw", retained=1), dict(event="complete")]) for n in (2, 4)]
    new = [dict(status="pending", visited=r["visited"] + [5], events=r["events"][:-1]) for r in old]
    batches = [["pending", "pending"], ["complete", "pending"]]
    later = [["pending", "pending"]]
    checked = []
    verify = replay_both(lambda h, r: checked.append((h, r)), old, batches)
    verify(batches + later, new)
    assert checked == [(batches, old), (later, new)]
    with pytest.raises(ValueError, match="original requests"):
        verify(batches[:1] + later, new)
    with pytest.raises(ValueError, match="trajectory"):
        verify(batches, [new[0], dict(new[1], visited=[0, 1, 2, 5])])
    with pytest.raises(ValueError, match="trajectory"):
        verify(batches, [dict(new[0], events=[dict(event="draw", retained=0)]), new[1]])
    with pytest.raises(ValueError, match="complete pilot"):
        replay_both(None, new, batches)
