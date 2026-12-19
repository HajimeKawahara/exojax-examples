"""Check seed interpolation separately from any nonlinear equilibrium."""

from itertools import product

import numpy as np
import pytest

from seed_grid import predictor


P = np.array(list(product((-1., 0., 1.), (.2, .6, 1.2), (-2.3, -.7, 0.))))
T = np.column_stack([1900.+100.*P[:, 0], 3500.+30.*P[:, 1], 3100.-20.*P[:, 2]])
BOUNDS = P.min(axis=0), P.max(axis=0), [1500., 4500.]


def test_vertices_interiors_and_grid_planes():
    seed = predictor(P[::-1], T[::-1], *BOUNDS)
    for p, t in zip(P, T, strict=True):
        np.testing.assert_array_equal(seed(p), np.log(t))
    cell = T.reshape(3, 3, 3, -1)[:2, :2, :2]
    np.testing.assert_allclose(seed([-.5, .4, -1.5]), np.log(cell).mean(axis=(0, 1, 2)), atol=1.e-14, rtol=0.)
    center = np.array([0., .6, -.7])
    for v in np.eye(3)*1.e-10:
        np.testing.assert_allclose(seed(center-v), seed(center+v), atol=1.e-10, rtol=0.)


@pytest.mark.parametrize("point", [[-1.01, .4, -1.], [0., .1, -1.], [0., 1., np.nan], [0., .4]])
def test_reject_extrapolation(point):
    with pytest.raises(ValueError):
        predictor(P, T, *BOUNDS)(point)


def test_reject_missing_duplicate_and_invalid_anchors():
    for p, t in ((P[:-1], T[:-1]), (np.vstack((P[:-1], P[1])), T), (P, T*2.)):
        with pytest.raises(ValueError):
            predictor(p, t, *BOUNDS)
