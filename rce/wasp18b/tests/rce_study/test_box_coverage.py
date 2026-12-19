"""Box probabilities and equal-tail coverage with the original prior edges."""

import numpy as np
import pytest
from scipy.special import ndtr

from box_coverage import marginal_cdf


def test_independent_and_per_trial_truth():
    rng = np.random.default_rng(381)
    m = rng.normal(size=(73, 3))
    lo, hi = np.array([-1., .2, -2.3]), np.array([1., 1.2, 0.])
    sd = np.array([.3, .5, .1])
    p = rng.uniform(lo, hi, size=m.shape)
    p[0], p[1] = lo, hi
    q, z, r = [(a-m)/sd for a in (lo, p, hi)]
    # Tail subtraction must use the better-conditioned half-plane.
    analytic = np.where(q > 0., ndtr(-q)-ndtr(-r), ndtr(r)-ndtr(q))
    part = np.where(q > 0., ndtr(-q)-ndtr(-z), ndtr(z)-ndtr(q))
    mass, ranks = marginal_cdf(m, np.diag(sd**2), lo, hi, p, order=32)
    np.testing.assert_allclose(mass, analytic.prod(axis=1), rtol=1.e-11, atol=0.)
    np.testing.assert_allclose(ranks, part/analytic, rtol=1.e-11, atol=1.e-15)
    np.testing.assert_array_equal(ranks[:2], [np.zeros(3), np.ones(3)])


def test_correlated_permutation_and_symmetry():
    cov = np.array([[.4, -.24, .05], [-.24, .3, .1], [.05, .1, .33]])
    means = np.array([[0., 0., 0.], [-1., .4, -.2]])
    lo, hi, p = -np.ones(3), np.ones(3), np.zeros(3)
    mass, ranks = marginal_cdf(means, cov, lo, hi, p, order=36)
    np.testing.assert_allclose(ranks[0], .5, atol=1.e-12)
    flip = [1, 2, 0]
    other, test = marginal_cdf(means[:, flip], cov[flip][:, flip], lo, hi, p, order=28)
    np.testing.assert_allclose(mass, other, atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(ranks[:, flip], test, atol=1.e-12, rtol=0.)


def test_reject_outside_prior_or_unresolved_tail():
    with pytest.raises(ValueError, match="Invalid"):
        marginal_cdf([[0., 0., 0.]], np.eye(3), -np.ones(3), np.ones(3), [1., 2., 0.], order=16)
    with pytest.raises(ValueError, match="Unresolved"):
        marginal_cdf([[100., 0., 0.]], np.eye(3), -np.ones(3), np.ones(3), np.zeros(3), order=16)
