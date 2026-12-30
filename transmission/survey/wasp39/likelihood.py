"""Whiten radius or depth residuals after Gaussian offset marginalization."""
import numpy as np

from run import WORK

OFFSET = 200.


def training():
    with np.load(WORK/"coarse1/training.npz") as f:
        return dict(f)


class Binned:
    """Score B, B+S, B+S+M. Omit only constants shared by gas hypotheses."""
    def __init__(self, data, offset=OFFSET):
        j = data["j"]
        self.j = j
        self.a = data["B"][j, np.arange(len(j))]
        split = j[np.flatnonzero(data["det"])[0]]
        self.y = [data["y"+b] for b in "BSM"]
        self.err = [data["e"+b] for b in "BSM"]
        u = np.arange(len(self.y[0])) >= split
        self.design = []
        for matrix, sigma in zip((np.array([~u,u]), np.ones((1,len(self.y[1]))),
                                  np.ones((1,len(self.y[2])))), self.err):
            v = matrix/sigma
            norm = np.linalg.norm(v,axis=1)
            v /= norm[:,None]
            self.design.append(v * np.sqrt(1.-1./np.hypot(1., offset*norm))[:,None])

    def residual(self, pred):
        g = np.bincount(self.j, pred[0]*self.a)
        result = []
        for y, e, v, mu in zip(self.y, self.err, self.design, (g, *pred[1:])):
            z = (mu - y)/e
            result.append(z - (v @ z) @ v)
        return result

    def __call__(self, pred):
        return -.5*np.cumsum([z@z for z in self.residual(pred)])
