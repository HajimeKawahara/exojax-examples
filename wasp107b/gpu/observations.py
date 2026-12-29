"""Use identical masks and calibration in native and compressed likelihoods."""
from functools import cached_property

import numpy as np
from scipy.linalg import cholesky, cho_solve, eigh, solve_triangular
from scipy.sparse import csr_matrix

from covariance import inputs as inputs, model

TARGETS = ("CO", "CH4")


def target_mask(g, gas):
    assert gas in TARGETS
    return g["eligible"] & (g["d"] == (gas == "CO"))


def total(g, variant="base", step=150.):
    # Integrate over an independent detector offset with zero Gaussian mean.
    return model(g, variant) + step**2 * np.outer(g["d"], g["d"])


class Observation:
    def __init__(self, data, covariance, wave, project=None, mask=None):
        if mask is None:
            mask = np.ones(len(data), bool)
        self.mask = mask
        self.data = data[mask]
        self.wave = wave[mask]
        self.d = self.wave > 3.77
        self.project = None if project is None else csr_matrix(project[mask])
        self.cov = covariance[np.ix_(mask, mask)]
        self.L = cholesky(self.cov, lower=True)
        self.logdet = 2.*np.log(self.L.diagonal()).sum()

    def observe(self, y):
        return y[self.mask] if self.project is None else self.project @ y

    def white(self, r):
        return solve_triangular(self.L, r, lower=True, check_finite=False)

    def solve(self, r):
        return cho_solve((self.L, True), r, check_finite=False)

    def residual(self, y):
        return self.white(self.data-self.observe(y))

    def logp(self, y):
        r = self.residual(y)
        return -.5*(r @ r + self.logdet + len(r)*np.log(2.*np.pi))

    @cached_property
    def precision(self):
        return self.solve(np.eye(len(self.data)))


def means(g, cov, mask=None):
    b = g["b"]
    return Observation(g["u"], b @ cov @ b.T, g["bwave"], b, mask)


def matched(g, fraction=0.):
    bins = g["coverage"] >= fraction
    columns = np.any(g["b"][bins] > 0, axis=0)
    return bins, columns


class Conditional:
    """Native rows given the entire observed vector of compressed depths."""
    def __init__(self, g, c, mask):
        self.mask = mask
        self.b = csr_matrix(g["b"])
        self.u = g["u"]
        v = c @ g["b"].T
        self.gain = cho_solve((cholesky(self.b @ v, lower=True), True), v[mask].T).T
        s = c[np.ix_(mask, mask)] - self.gain @ v[mask].T
        self.cov = (s+s.T)/2.

    @cached_property
    def whitener(self):
        values, vectors = eigh(self.cov)
        tol = values.max()*1.e-10
        assert values.min() > -tol
        keep = values > tol
        return (vectors[:, keep]/np.sqrt(values[keep])).T

    def mean(self, spectrum):
        return spectrum[self.mask] + self.gain @ (self.u - self.b @ spectrum)

    def project(self, change):
        return change[self.mask] - self.gain @ (self.b @ change)

    def white(self, v):
        return self.whitener @ v
