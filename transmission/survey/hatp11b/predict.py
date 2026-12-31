"""A common normalized predictive density for synthetic and held-out visits."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse
from scipy.linalg import helmert, cholesky, solve_triangular
from scipy.special import logsumexp

from atmosphere import illuminate
from contrast import groups, displacement, operators
from likelihood import OFFSET


@dataclass
class Projection:
    dest: np.ndarray
    source: np.ndarray
    matrix: np.ndarray
    constant: float

    def observed(self, y):
        return (np.asarray(y)[..., self.dest]-3400.) @ self.matrix.T


def geometry(data, kind, shift=0, matched=False, resolution=300, phase=0.):
    """Whiten over all bins in a detector, without assuming adjacent bins independent."""
    parts = []
    for det in np.unique(data["det"]):
        idx = np.flatnonzero(data["det"] == det)
        d = {k:data[k][idx] for k in ("wave", "pixel", "det", "sigma")}
        if shift:
            dst, src = displacement(d, shift)
            if matched:
                src = dst
            available = np.zeros(len(idx), bool)
            available[dst] = True
            lengths = []
            for q in groups(d, resolution, phase):
                keep = q[available[q]]
                if len(keep):
                    lengths.extend(len(z) for z in np.split(keep, np.flatnonzero(np.diff(keep) != 1)+1))
            h = sparse.block_diag([helmert(n) for n in lengths], format="csr")
        else:
            src = dst = np.arange(len(idx))
            a, h = operators(d, resolution, phase)
        if kind != "H" and shift:
            raise ValueError("Shifts are comparisons of matched contrasts")
        m = {"N": sparse.eye(len(idx), format="csr"), "H": h}.get(kind)
        if m is None:
            if kind != "B":
                raise KeyError(kind)
            m = a
        take = idx[dst]
        c = data["covariance"][np.ix_(take, take)]
        cov = m @ c @ m.T
        if kind == "H":
            np.testing.assert_allclose(m @ np.ones(len(take)), 0., atol=1.e-12)
        else:
            cov += OFFSET**2
        lower = cholesky(cov, lower=True)
        const = -.5*len(lower)*np.log(2*np.pi)-np.log(np.diag(lower)).sum()
        mat = solve_triangular(lower, m.toarray(), lower=True)
        parts.append(Projection(take, idx[src], mat, float(const)))
    return parts


@jax.jit
def whitened(planet, temp, f, ratios, sources, matrix):
    """Model rows. Use the full fixed response for every source column."""
    pred = jax.vmap(illuminate, in_axes=(0, None, 0, 0))(planet, ratios, temp, f)
    pred = pred.at[:, 0, :].add(-3400.)
    return pred[:, :, sources] @ matrix.T


@jax.jit
def log_kernel(observed, models):
    """All observation by particle log densities, omitting only the fixed normalizer."""
    mean, u, v = models[:, 0, :], models[:, 1, :], models[:, 2, :]
    def inner(a, b):
        return jnp.sum(a*b, axis=-1)
    aa, ab, bb = 1.+inner(u,u), inner(u,v), 1.+inner(v,v)
    det = aa*bb-ab**2
    dot = (observed @ models.reshape((-1, models.shape[-1])).T).reshape((len(observed), len(models), 3))
    sq = inner(observed,observed)[:, None]+inner(mean,mean)-2.*dot[:, :, 0]
    a, b = dot[:, :, 1]-inner(mean,u), dot[:, :, 2]-inner(mean,v)
    return -.5*(sq-(bb*a*a+aa*b*b-2.*ab*a*b)/det+jnp.log(det))


def prepare_z(geometry, y):
    return [jnp.asarray(p.observed(np.atleast_2d(y))) for p in geometry]


def density(projection, z, planet, temp, f, ratios):
    values = []
    for piece, obs in zip(projection, z, strict=True):
        model = whitened(planet, temp, f, ratios, jnp.asarray(piece.source), jnp.asarray(piece.matrix))
        values.append(log_kernel(obs, model)+piece.constant)
    return values


def joint_score(y, projection, planet, temp, ratios, logw, order=6):
    """G2 score for every training arm, including a new uniform spot fraction."""
    if not np.all(np.isfinite(y)):
        raise ValueError("Missing required observations")
    z = prepare_z(projection, y)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    blocks = []
    for begin in range(0, len(temp), 512):
        sl = slice(begin, begin+512)
        terms = []
        for f, w in zip(.1*(nodes+1.), weights*.5, strict=True):
            part = density(projection, z, jnp.asarray(planet[sl], dtype=float),
                           jnp.asarray(temp[sl]), jnp.full(len(temp[sl]), f), jnp.asarray(ratios))
            rows = np.stack([np.asarray(element[0]) for element in part])
            terms.append(np.vstack((rows, rows.sum(0)))+np.log(w))
        blocks.append(logsumexp(terms, axis=0))
    likelihood = np.concatenate(blocks, axis=1)
    norm = logsumexp(logw, axis=0)
    if not np.all(np.isfinite(norm)) or not np.all(np.isfinite(likelihood)):
        raise ArithmeticError("Invalid mixture")
    post = likelihood.T[:, :, None]+(logw-norm)[:, None, :]
    logp = logsumexp(post, axis=0)
    peak = np.exp((post-logp).max(0))
    ess = np.exp(-logsumexp(2.*(post-logp), axis=0))
    return dict(logp=logp, delta=logp[:, 1::2]-logp[:, ::2], ess=ess, peak=peak)
