"""Conditional log scores for exact disjoint bins with diagonal noise."""
import numpy as np
from scipy.special import logsumexp
from methods.shared_evidence.integrals import summarize


class Detail:
    """Use redundant whitened coordinates constrained to the bin null space."""
    def __init__(self, data):
        j = self.j = data["j"]
        self.e = data["eG"]
        self.start = np.r_[0, 1+np.flatnonzero(np.diff(j))]
        self.a = data["B"][j,np.arange(len(j))]
        if not np.array_equal(j[self.start],np.arange(len(self.start))):
            raise ValueError("Need consecutive disjoint bins.")
        np.testing.assert_allclose(self.a, (data["eB"][j]/self.e)**2, atol=1.e-12, rtol=0.)

    def means(self, x):
        return np.add.reduceat(self.a*x, self.start, axis=-1)

    def __call__(self, x):
        return (x-self.means(x)[...,self.j])/self.e

    def log_update(self, obs, pred):
        """Log density relative to a featureless within-bin prediction."""
        d = self(obs)
        result = []
        for start in range(0,len(pred),512):
            m = self(pred[start:start+512])
            result.append(m @ d - .5*np.einsum("ij,ij->i",m,m))
        return np.concatenate(result)


def paired(log_base, binned, update):
    """Joint log masses of three coarse and three native likelihoods."""
    coarse = (log_base[:,None] if log_base.ndim==1 else log_base)+binned
    return summarize(np.column_stack((coarse,coarse+update[:,None])))


def quantiles(x, log_w, q=(.16,.5,.84)):
    i = np.argsort(x)
    w = np.exp(log_w[i]-logsumexp(log_w))
    return np.interp(q, np.cumsum(w)-.5*w, x[i])
