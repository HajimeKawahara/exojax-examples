"""Deterministic initial log temperatures from a complete prior grid."""

from math import prod

import numpy as np
from scipy.interpolate import RegularGridInterpolator


def predictor(points, temperatures, lower, upper, valid_range):
    """Prepare an in-domain initial guess only. No flux or sensitivity is interpolated."""
    p, t, lo, hi, limits = map(np.asarray, (points, temperatures, lower, upper, valid_range))
    if (p.ndim != 2 or p.shape[1] != 3 or t.ndim != 2 or len(t) != len(p) or t.shape[1] < 2
            or lo.shape != (3,) or hi.shape != (3,) or limits.shape != (2,)
            or not all(np.isfinite(a).all() for a in (p, t, lo, hi, limits))
            or not (lo < hi).all() or not 0. < limits[0] < limits[1]
            or not ((limits[0] <= t) & (t <= limits[1])).all()):
        raise ValueError("Invalid initial temperature grid")
    axes = tuple(np.unique(a) for a in p.T)
    sizes = tuple(map(len, axes))
    if (prod(sizes) != len(p) or len(np.unique(p, axis=0)) != len(p)
            or not np.array_equal(lo, p.min(axis=0)) or not np.array_equal(hi, p.max(axis=0))):
        raise ValueError("Incomplete prior grid")
    order = np.lexsort(p.T[::-1])
    guess = RegularGridInterpolator(axes, np.log(t[order]).reshape(*sizes, -1), bounds_error=True)

    def evaluate(point):
        point = np.asarray(point)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError("Invalid request")
        x = guess(point[None])[0]
        if not ((np.log(limits[0]) <= x) & (x <= np.log(limits[1]))).all():
            raise ValueError("Initial temperature outside table")
        return x

    return evaluate
