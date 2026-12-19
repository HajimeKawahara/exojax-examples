"""Check determinant, normalized likelihood and derivative of a fixed transform."""

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from correlated import decorrelate


def test_constant_observation_covariance_preserves_the_full_density_and_score():
    rng = np.random.default_rng(7705)
    s = np.geomspace(1.e-5, 5.e-4, 13)
    basis = rng.normal(size=(len(s), 2))
    c = np.eye(len(s))+basis@basis.T
    r = s*rng.normal(size=len(s))
    j = rng.normal(size=(len(s), 3))*s[:, None]
    transform, errors = decorrelate(s, c)
    covariance = s[:, None]*c*s
    np.testing.assert_allclose(np.linalg.det(transform), 1., atol=1.e-13, rtol=0.)
    np.testing.assert_allclose(transform@covariance@transform.T, np.diag(errors**2), atol=1.e-19)
    change = transform@r
    ll = -.5*np.sum((change/errors)**2+np.log(2*np.pi*errors**2))
    reference = multivariate_normal.logpdf(r, cov=covariance)
    np.testing.assert_allclose(ll, reference, rtol=1.e-11)
    np.testing.assert_allclose((transform@j).T@(change/errors**2),
                               j.T@np.linalg.solve(covariance, r), rtol=1.e-11)


def test_identity_and_invalid_covariances():
    matrix, errors = decorrelate([2., 7.], np.eye(2))
    np.testing.assert_allclose(matrix, np.eye(2))
    np.testing.assert_array_equal(errors, [2., 7.])
    for s, c in [([], []), ([1., 1.], np.eye(3)), ([0.], np.eye(1)), ([1.], [[np.nan]]),
                 ([1., 2.], [[1., .5], [0., 1.]])]:
        with pytest.raises(ValueError):
            decorrelate(s, c)
    with pytest.raises(np.linalg.LinAlgError):
        decorrelate([1., 1.], np.ones((2, 2)))
