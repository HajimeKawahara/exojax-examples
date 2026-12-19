"""Locate changes of the minmod choice along a log-temperature tangent."""

import numpy as np


def slopes(pressure, log_temperature):
    """Secants between pressure nodes, including the massless lower boundary."""
    p = np.asarray(pressure)
    x = np.asarray(log_temperature)
    if (p.ndim != 1 or len(p) < 3 or p.shape != x.shape or np.any(p <= 0)
            or not np.all(np.diff(p) > 0) or not np.all(np.isfinite(p) & np.isfinite(x))):
        raise ValueError("Invalid log-pressure coordinates")
    return np.diff(x) / np.diff(np.log(p))


def choices(secant):
    """Interior cells in order from index one. Zero is flat, one left, two right."""
    left, right = secant[:-1], secant[1:]
    return np.where(left * right > 0, np.where(abs(left) < abs(right), 1, 2), 0)


def first_change(pressure, x, tangent):
    """First signed displacement where a slope hits zero or its neighbour."""
    slope, speed = (slopes(pressure, v) for v in (x, tangent))
    if np.any(slope == 0) or np.any(np.diff(slope) == 0):
        raise ValueError("The anchor is already on a minmod boundary")
    values, rates = np.r_[slope, np.diff(slope)], np.r_[speed, np.diff(speed)]
    moving = rates != 0
    if not np.any(moving):
        raise ValueError("No changing secants")
    roots = -values[moving] / rates[moving]
    step = float(roots[np.argmin(abs(roots))])
    cells = np.flatnonzero(choices(slope) != choices(slope + step * 1.000001 * speed)) + 1
    if not len(cells):
        raise ValueError("Unresolved minmod boundary")
    return step, cells.tolist()
