"""Physical NUTS audits include the random selection of the retained leaf."""

import pytest

from selection import check


@pytest.mark.parametrize("warmup", [0, 1])
def test_short_selection(linear_trajectory, warmup):
    plan, run, bank = linear_trajectory(warmup=warmup, draws=4, step_size=.04 if warmup else .6)
    result = check(plan, 0, run, bank)
    assert len(result["checks"]) == 4+warmup
    assert result["draws"] == len(run["visited"])-1
    assert max(c["maximum_error"] for c in result["checks"]) < 1.e-9
    if not warmup:
        assert any(c["excluded_subtree"] for c in result["checks"])
    run["events"][-2]["step_size"] *= 2.
    with pytest.raises(ValueError, match="adaptation"):
        check(plan, 0, run, bank)
    run["events"][-2]["step_size"] /= 2.
    keep = result["checks"][-1]["retained"]
    run["events"][-2]["theta"] = run["visited"][int(keep == 0)]
    with pytest.raises(ValueError, match="retained proposal"):
        check(plan, 0, run, bank)
