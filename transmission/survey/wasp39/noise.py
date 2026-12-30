"""Gaussian likelihoods for the secondary sensitivity checks."""
import numpy as np
from scipy.linalg import block_diag, solve_triangular
from scipy.sparse import csr_matrix

from likelihood import OFFSET
from measure import BASE


def spot(wave):
    """Linearized depth per 2% coverage difference for a 4800 K patch."""
    a = 14387.77/wave
    return .02*BASE*(1.-np.expm1(a/5500.)/np.expm1(a/4800.))


def segments(wave, width):
    return np.r_[0,np.cumsum(np.diff(wave)>1.5*width[:-1])]


def covariance(sigma, group, rho):
    blocks = [rho**np.abs(np.subtract.outer(idx,idx)) for i in np.unique(group)
              if (idx:=np.flatnonzero(group==i)).size]
    return block_diag(*blocks)*sigma[:,None]*sigma[None,:]


class Noise:
    """Exact offset integral. Return sufficient terms for a single shared nuisance."""
    def __init__(self,t,b,a=None,*,rho=0.,scale=1.,offset=OFFSET,limit=np.inf):
        self.keep = t["w"+b]<limit
        w,d,e = (t[k+b][self.keep] for k in "wde")
        e = e*scale
        det = t["det"][self.keep] if b=="G" else np.zeros(len(w),int)
        segment = segments(w,d)
        self.a = None if a is None else csr_matrix(a)
        if a is None:
            self.sigma = e
            self.phi = rho*(np.diff(segment)==0)
            self.root = None
        else:
            self.phi = None
            if rho:
                cov = self.a @ covariance(e,segment,rho) @ self.a.T
                self.root = np.linalg.cholesky(cov)
            else:
                self.root = None
                self.sigma = np.sqrt(self.a.power(2)@(e**2))
        u = self.whiten(offset*(det==np.unique(det)[:,None]))
        self.v = solve_triangular(np.linalg.cholesky(np.eye(len(u))+u@u.T),u,lower=True)
        template = self.whiten(spot(w))
        self.h = template-(template@self.v.T)@self.v
        self.q = self.h@template

    def whiten(self,x):
        if self.a is not None:
            x = (self.a@x.T).T
        if self.root is not None:
            return solve_triangular(self.root,x.T,lower=True,check_finite=False).T
        z = x/self.sigma
        if self.phi is not None and self.phi.any():
            z[...,1:] = (z[...,1:]-self.phi*z[...,:-1])/np.sqrt(1.-self.phi**2)
        return z

    def __call__(self,r):
        z = self.whiten(r if self.keep.all() else r[:,self.keep])
        chi = np.einsum("ij,ij->i",z,z)-np.sum((z@self.v.T)**2,axis=1)
        return chi, z@self.h, self.q


def joint(terms, shared=False):
    chi = np.cumsum(np.column_stack([c[0] for c in terms]),axis=1)
    if shared:
        h = np.cumsum(np.column_stack([c[1] for c in terms]),axis=1)
        q = np.cumsum([c[2] for c in terms])
        chi -= h**2/(1.+q)
    return -.5*chi
