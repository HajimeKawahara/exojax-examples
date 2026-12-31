"""Fixed detector-space sampling and normalized joint predictive scores."""
import numpy as np
from scipy import sparse
from scipy.linalg import cholesky, helmert, solve_triangular
from scipy.special import logsumexp


def groups(d, resolution=300, phase=0.):
    wave, pixel, det = (d[k] for k in ("wave", "pixel", "det"))
    labels = np.empty(len(wave), int)
    for i in np.unique(det):
        flag = det == i
        w = wave[flag]
        if np.any(np.diff(w) <= 0):
            raise ValueError("Wavelengths must increase within each detector")
        labels[flag] = np.floor(resolution*np.log(w/w[0])+phase).astype(int)
    cuts = (np.diff(det) != 0) | (np.abs(np.diff(pixel)) != 1) | (np.diff(labels) != 0)
    return np.split(np.arange(len(wave)), np.where(cuts)[0]+1)


def operators(d, resolution=300, phase=0.):
    weights = 1./np.square(d["sigma"])
    if not np.all(np.isfinite(weights) & (weights > 0)):
        raise ValueError("Invalid design weights")
    bins = groups(d, resolution, phase)
    a = sparse.block_diag([(weights[i]/weights[i].sum())[None, :] for i in bins], format="csr")
    h = sparse.block_diag([helmert(len(i)) for i in bins], format="csr")
    return a, h


def push(a, y, c):
    """A linear image of one observation. Leading axes index draws."""
    return (a @ y.T).T, (a @ c) @ a.T


class Normal:
    def __init__(self, covariance):
        self.factor = cholesky(covariance, lower=True)
        self.constant = -np.log(self.factor.diagonal()).sum() - .5*len(covariance)*np.log(2*np.pi)

    def whiten(self, y):
        return solve_triangular(self.factor, np.asarray(y).T, lower=True).T

    def logpdf(self, y):
        return self.constant - .5*np.square(self.whiten(y)).sum(-1)

    def mixture(self, y, means, logw):
        logw = np.asarray(logw)
        if logw.shape != (len(means),) or not np.isfinite(logsumexp(logw)):
            raise ValueError("No normalized forecast")
        u = self.logpdf(y-means) + logw - logsumexp(logw)
        score = logsumexp(u)
        return float(score), float(1./np.sum(np.exp(2.*(u-score))))


def displacement(d, delta):
    """Indices for a pixel shift without wrapping, detector mixing or gap filling."""
    key = list(zip(d["det"], d["pixel"], strict=True))
    lookup = {x: i for i, x in enumerate(key)}
    if len(key) != len(lookup):
        raise ValueError("Duplicated pixel")
    src = np.array([lookup.get((det, pix-delta), -1) for det, pix in key])
    return np.flatnonzero(src >= 0), src[src >= 0]
