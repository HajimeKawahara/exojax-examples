"""Independent polynomial checks for the opacity floor diagnostic."""

from fractions import Fraction as Q

import pytest

from clip_margin import interval


def cubic(weight=.25):
    # On both rows the value is inverse temperature cubed, plus a row offset.
    return dict(inverse=[.25, .75], floor=.25, weight=weight,
                f=[[.25**3, .75**3], [.25**3+.5, .75**3+.5]],
                g=[[3*.25**2, 3*.75**2]]*2)


@pytest.mark.parametrize("weight,side", [(.5, "above"), (0., "below"), (.25, "unresolved")])
def test_polynomial_and_log_temperature_slope(weight, side):
    result = interval(cubic(weight), 2., .125)
    assert result["side"] == side
    assert result["floor_distance"] == .5*weight-.125
    assert result["slope"] == -3./8.
    for i in range(-32, 33):
        t = 2+Q(i, 256)
        y = t**-3+Q(weight)/2-Q(1, 4)
        assert result["minimum"] <= y <= result["maximum"]
        assert 3/t**3 <= result["maximum_slope"]


def test_unresolved_interior_and_knot():
    assert interval(cubic(.251), 2., .125)["side"] == "unresolved"
    with pytest.raises(ValueError, match="knot"):
        interval(cubic(), 2., 1.)
    with pytest.raises(ValueError, match="weight"):
        interval(cubic(1.01), 2., .125)
