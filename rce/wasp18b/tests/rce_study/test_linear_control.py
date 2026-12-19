"""A tilted response with different uncertainties in each bin."""

import jax
import numpy as np
import pytest

import linear_control


def test_local_quadratic_including_bounds():
    p = np.array([.3, .4])
    f = np.array([9., -2., .5])
    j = np.array([[1., 3.], [2., 2.], [-3., 4.]])
    y, s = f + [1., -1., .2], np.array([.5, 2., 1.])
    fun = linear_control.density(p, f, j, y, s)
    q = np.array([0., .2])
    (value, status), gradient = jax.value_and_grad(fun, has_aux=True)(q)
    residual = (y-f-j@(q-p))/s
    assert status.status == 0
    np.testing.assert_allclose(value, -.5*residual@residual-np.log(s*np.sqrt(2*np.pi)).sum(), rtol=2.e-6)
    np.testing.assert_allclose(gradient, j.T@(residual/s), rtol=2.e-6)


@pytest.mark.parametrize("jac, sigma", [([[1.]], [0.]), ([[np.nan]], [1.]), ([[1., 2.]], [1.])])
def test_reject_unusable_reference(jac, sigma):
    with pytest.raises(ValueError, match="Invalid linear"):
        linear_control.density([.4], [.2], jac, [.1], sigma)
